"""Read-only diagnostics of a run and of its topics, and the ledger by day.

The keyword overlaps compare a topic's top keywords the way topic labelling does: as sets of the
first `LabelConfig.prompt_keywords` terms, by their Jaccard overlap.
"""

from collections import defaultdict
from collections.abc import Iterable
from typing import Any

import sqlalchemy as sa

from narrative_drift.api import schemas
from narrative_drift.api.queries import articles
from narrative_drift.llm import ledger
from narrative_drift.llm.labels import LabelConfig
from narrative_drift.llm.store import topic_labels
from narrative_drift.signals.store import signals
from narrative_drift.topics.store import assignments, checkpoints, topic_states

KEYWORDS = LabelConfig.prompt_keywords
RELABEL_OVERLAP = LabelConfig.relabel_overlap
DRIVERS = 10

_created_at = sa.column("created_at", sa.DateTime(timezone=True))


def _terms(keywords: Iterable[Any]) -> frozenset[str]:
    """The top terms of a stored keyword list: dicts with a `term`, or plain terms."""
    terms = []
    for keyword in keywords:
        terms.append(keyword["term"] if isinstance(keyword, dict) else keyword)
        if len(terms) == KEYWORDS:
            break
    return frozenset(terms)


def _jaccard(a: frozenset[str], b: frozenset[str]) -> float | None:
    union = a | b
    return len(a & b) / len(union) if union else None


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def run_diagnostics(conn: sa.Connection, run: str) -> schemas.RunDiagnostics:
    """Articles, outliers, topics, label coverage, keyword stability and shifts per checkpoint."""
    cp = checkpoints.c
    periods = conn.execute(
        sa.select(cp.id, cp.period_start, cp.period_end)
        .where(cp.run_name == run)
        .order_by(cp.period_end)
    ).all()
    in_run = sa.select(cp.id).where(cp.run_name == run)

    sizes = {
        row.checkpoint_id: row
        for row in conn.execute(
            sa.select(
                assignments.c.checkpoint_id,
                sa.func.count().label("articles"),
                sa.func.count().filter(assignments.c.topic_id.is_(None)).label("outliers"),
            )
            .where(assignments.c.checkpoint_id.in_(in_run))
            .group_by(assignments.c.checkpoint_id)
        )
    }
    shift_counts: dict[int, dict[str, int]] = defaultdict(dict)
    for row in conn.execute(
        sa.select(signals.c.checkpoint_id, signals.c.signal_type, sa.func.count().label("n"))
        .where(signals.c.checkpoint_id.in_(in_run))
        .group_by(signals.c.checkpoint_id, signals.c.signal_type)
    ):
        shift_counts[row.checkpoint_id][row.signal_type] = row.n

    # The period end of each topic's first label: from then on it has a label in effect.
    first_labelled = {
        row.topic_id: row.period_end
        for row in conn.execute(
            sa.select(topic_labels.c.topic_id, sa.func.min(cp.period_end).label("period_end"))
            .join(checkpoints, cp.id == topic_labels.c.checkpoint_id)
            .where(cp.run_name == run)
            .group_by(topic_labels.c.topic_id)
        )
    }

    states: dict[int, list[sa.Row]] = defaultdict(list)
    for row in conn.execute(
        sa.select(
            topic_states.c.checkpoint_id,
            topic_states.c.topic_id,
            topic_states.c.status,
            topic_states.c.keywords,
        ).where(topic_states.c.checkpoint_id.in_(in_run))
    ):
        states[row.checkpoint_id].append(row)

    previous: dict[int, frozenset[str]] = {}
    result = []
    for period in periods:
        overlaps = []
        active = labelled = 0
        current: dict[int, frozenset[str]] = {}
        for state in states.get(period.id, []):
            terms = _terms(state.keywords)
            current[state.topic_id] = terms
            if state.topic_id in previous:
                overlap = _jaccard(previous[state.topic_id], terms)
                if overlap is not None:
                    overlaps.append(overlap)
            if state.status == "active":
                active += 1
                labelled_from = first_labelled.get(state.topic_id)
                labelled += labelled_from is not None and labelled_from <= period.period_end
        size = sizes.get(period.id)
        result.append(
            schemas.CheckpointDiagnostics(
                checkpoint_id=period.id,
                period_start=period.period_start,
                period_end=period.period_end,
                articles=size.articles if size else 0,
                outliers=size.outliers if size else 0,
                topics=active,
                labelled_share=labelled / active if active else None,
                keyword_stability=_mean(overlaps),
                shifts=schemas.SignalCounts(**shift_counts.get(period.id, {})),
            )
        )
        previous = current
    return schemas.RunDiagnostics(run=run, checkpoints=result)


def topic_diagnostics(
    conn: sa.Connection, run: str, topic_id: int
) -> schemas.TopicDiagnostics | None:
    """A topic's spread and keyword overlaps per checkpoint, its relabelling and the articles
    nearest its centre; None if the run never had the topic."""
    cp, c = checkpoints.c, topic_states.c
    states = conn.execute(
        sa.select(cp.id, cp.period_start, cp.period_end, c.status, c.article_count, c.keywords)
        .join(checkpoints, cp.id == c.checkpoint_id)
        .where(cp.run_name == run, c.topic_id == topic_id)
        .order_by(cp.period_end)
    ).all()
    if not states:
        return None
    ids = [state.id for state in states]
    distances = {
        row.checkpoint_id: row.mean
        for row in conn.execute(
            sa.select(
                assignments.c.checkpoint_id, sa.func.avg(assignments.c.distance).label("mean")
            )
            .where(assignments.c.checkpoint_id.in_(ids), assignments.c.topic_id == topic_id)
            .group_by(assignments.c.checkpoint_id)
        )
    }
    labels = conn.execute(
        sa.select(
            topic_labels.c.checkpoint_id,
            cp.period_start,
            cp.period_end,
            topic_labels.c.label,
            topic_labels.c.keywords,
        )
        .join(checkpoints, cp.id == topic_labels.c.checkpoint_id)
        .where(cp.run_name == run, topic_labels.c.topic_id == topic_id)
        .order_by(cp.period_end)
    ).all()
    terms_at = {state.id: _terms(state.keywords) for state in states}

    history = []
    previous_terms: frozenset[str] | None = None
    for state in states:
        terms = terms_at[state.id]
        in_effect = [label for label in labels if label.period_end <= state.period_end]
        label_terms = _terms(in_effect[-1].keywords) if in_effect else None
        history.append(
            schemas.TopicCheckpointDiagnostics(
                checkpoint_id=state.id,
                period_start=state.period_start,
                status=state.status,
                article_count=state.article_count,
                mean_distance=distances.get(state.id),
                keyword_stability=(
                    None if previous_terms is None else _jaccard(previous_terms, terms)
                ),
                label_overlap=None if label_terms is None else _jaccard(label_terms, terms),
            )
        )
        previous_terms = terms

    relabels = []
    for index, label in enumerate(labels):
        previous = labels[index - 1] if index > 0 else None
        relabels.append(
            schemas.Relabel(
                checkpoint_id=label.checkpoint_id,
                period_start=label.period_start,
                label=label.label,
                previous_label=previous.label if previous else None,
                previous_overlap=(
                    None
                    if previous is None or label.checkpoint_id not in terms_at
                    else _jaccard(_terms(previous.keywords), terms_at[label.checkpoint_id])
                ),
            )
        )

    with_articles = [state for state in states if state.article_count > 0]
    driver_state = with_articles[-1] if with_articles else None
    drivers = []
    if driver_state is not None:
        rows = conn.execute(
            sa.select(
                assignments.c.article_id,
                assignments.c.distance,
                articles.c.title,
                articles.c.url,
                articles.c.published_at,
            )
            .join(articles, articles.c.id == assignments.c.article_id)
            .where(
                assignments.c.checkpoint_id == driver_state.id,
                assignments.c.topic_id == topic_id,
            )
            .order_by(assignments.c.distance.asc().nulls_last(), assignments.c.article_id)
            .limit(DRIVERS)
        ).all()
        drivers = [
            schemas.DriverArticle(
                rank=rank,
                article_id=row.article_id,
                title=row.title,
                url=row.url,
                published_at=row.published_at,
                distance=row.distance,
            )
            for rank, row in enumerate(rows, start=1)
        ]

    return schemas.TopicDiagnostics(
        run=run,
        topic_id=topic_id,
        label=labels[-1].label if labels else None,
        keyword_count=KEYWORDS,
        relabel_overlap=RELABEL_OVERLAP,
        history=history,
        relabels=relabels,
        driver_checkpoint=(
            None
            if driver_state is None
            else schemas.CheckpointRef(
                id=driver_state.id,
                run=run,
                period_start=driver_state.period_start,
                period_end=driver_state.period_end,
            )
        ),
        drivers=drivers,
    )


def llm_usage(conn: sa.Connection) -> list[schemas.LLMUsageRow]:
    """The ledger per UTC day of the call, provider, model and purpose, latest day first."""
    c = ledger.llm_calls.c
    day = sa.func.date(sa.func.timezone("UTC", _created_at)).label("day")
    rows = conn.execute(
        sa.select(
            day,
            c.provider,
            c.model,
            c.purpose,
            sa.func.count().label("calls"),
            sa.func.count().filter(c.cache_hit).label("cache_hits"),
            sa.func.sum(c.input_tokens).label("input_tokens"),
            sa.func.sum(c.output_tokens).label("output_tokens"),
            sa.func.coalesce(sa.func.sum(c.cost_usd), 0).label("cost_usd"),
            sa.func.count().filter(c.cost_usd.is_(None)).label("unpriced"),
        )
        .select_from(ledger.llm_calls)
        .group_by(day, c.provider, c.model, c.purpose)
        .order_by(day.desc(), c.provider, c.model, c.purpose)
    ).all()
    return [
        schemas.LLMUsageRow(
            day=row.day,
            provider=row.provider,
            model=row.model,
            purpose=row.purpose,
            calls=row.calls,
            cache_hits=row.cache_hits,
            input_tokens=int(row.input_tokens),
            output_tokens=int(row.output_tokens),
            cost_usd=float(row.cost_usd),
            unpriced=row.unpriced,
        )
        for row in rows
    ]
