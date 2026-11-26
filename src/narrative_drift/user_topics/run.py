"""Computing the results of user topics in a topic run: matches, states, shifts.

A user topic's results in a run are recomputed from scratch from its definition and the run's
checkpoints, so they are deterministic and never depend on what was computed before. The steps:

1. matching (see `matching`): the seed from the keyword articles, the threshold, the matches;
2. states (see `states`): per checkpoint from the first match on, over a trailing window;
3. shift detection with the detector of the stream's topics (`signals.detect`), for volume and
   drift only: a user topic is defined, not born, and is never retired;
4. attribution: the matched articles of a signal's window, ranked in the run's PCA space as for
   the stream's topics, and the keyword changes between the compared periods.

The results of a topic are written in one transaction, after locking its definition: a topic
that was deleted or changed while its results were computed is skipped, so stale results are
never written over those of a newer definition.
"""

import dataclasses
import logging
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import sqlalchemy as sa

from narrative_drift.signals import store as signal_store
from narrative_drift.signals.detect import (
    DRIFT,
    VOLUME,
    SignalConfig,
    detect_topic,
    rank_articles,
)
from narrative_drift.signals.run import period_indices
from narrative_drift.topics.model import TopicModelState
from narrative_drift.user_topics import matching, store
from narrative_drift.user_topics.states import Match, UserTopicState, history

logger = logging.getLogger(__name__)

SIGNAL_TYPES = (VOLUME, DRIFT)


@dataclass(frozen=True)
class UserTopicConfig:
    """Matching and keyword parameters, stored with every result so it stays traceable."""

    seed_quantile: float = 0.9
    """Quantile of the keyword articles' distances to the seed up to which articles without a
    keyword match too."""
    min_keyword_articles: int = 3
    """Keyword articles a user topic needs in a run before it has a seed."""
    top_keywords: int = 15

    def to_dict(self) -> dict[str, float | int]:
        return dataclasses.asdict(self)


class UserTopicRunError(Exception):
    """User topics cannot be computed for a run as requested."""


@dataclass
class UserTopicReport:
    topics: int = 0
    matched: int = 0
    signals: Counter = field(default_factory=Counter)


@dataclass(frozen=True)
class _Run:
    name: str
    checkpoint_ids: list[int]
    checkpoint_at: dict[int, int]
    """Checkpoint ID by period number."""
    period_index: dict[int, int]
    """Period number by checkpoint ID."""
    model_name: str
    state: TopicModelState


def result_params(config: UserTopicConfig, signal_config: SignalConfig) -> dict:
    """The parameters stored with a user topic's results."""
    return {"user_topics": config.to_dict(), "signals": signal_config.to_dict()}


def run_user_topics(
    engine: sa.Engine,
    run_name: str,
    config: UserTopicConfig,
    signal_config: SignalConfig,
    topic_ids: Sequence[int] | None = None,
) -> UserTopicReport:
    """Recompute the results in `run_name` of every user topic, or of those in `topic_ids`."""
    with engine.connect() as conn:
        checkpoints = signal_store.run_checkpoints(conn, run_name)
        if not checkpoints:
            raise UserTopicRunError(
                f"run {run_name!r} has no checkpoints; run `narrative-drift topics run` first"
            )
        index = period_indices(checkpoints)
        run = _Run(
            name=run_name,
            checkpoint_ids=[c.id for c in checkpoints],
            checkpoint_at={i: c for c, i in index.items()},
            period_index=index,
            model_name=checkpoints[0].params["embedding_model"],
            state=signal_store.model_state(conn, checkpoints[-1].id),
        )
        topics = store.list_topics(conn, topic_ids)

    params = result_params(config, signal_config)
    report = UserTopicReport()
    for topic in topics:
        results = _compute(engine, run, topic, config, signal_config, params)
        with engine.begin() as conn:
            if not store.lock_topic(conn, topic.id, topic.updated_at):
                logger.info("user topic %d changed while it was computed; skipped", topic.id)
                continue
            store.replace_results(conn, topic.id, run.name, run.checkpoint_ids, results)
        report.topics += 1
        report.matched += len(results.matches)
        report.signals.update(row.signal.signal_type for row in results.signals)
    return report


def format_table(topics: Sequence[store.UserTopic], results: dict[int, store.RunResult]) -> str:
    """The user topics with their figures in a run; `-` for a topic not computed there."""
    header = ("id", "name", "keywords", "keyword articles", "matched", "shifts")
    lines = []
    for topic in topics:
        result = results.get(topic.id)
        figures = (
            ("-", "-", "-")
            if result is None
            else (str(result.keyword_articles), str(result.matched_articles), str(result.shifts))
        )
        lines.append((str(topic.id), topic.name, ", ".join(topic.keywords), *figures))
    widths = [max(len(cell) for cell in column) for column in zip(header, *lines, strict=True)]
    numeric = {0, 3, 4, 5}
    return "\n".join(
        "  ".join(
            cell.rjust(width) if i in numeric else cell.ljust(width)
            for i, (cell, width) in enumerate(zip(cells, widths, strict=True))
        ).rstrip()
        for cells in (header, *lines)
    )


def _compute(
    engine: sa.Engine,
    run: _Run,
    topic: store.UserTopic,
    config: UserTopicConfig,
    signal_config: SignalConfig,
    params: dict,
) -> store.Results:
    pattern = matching.keyword_pattern(topic.keywords)
    with engine.connect() as conn:
        hits = store.keyword_hits(conn, run.checkpoint_ids, run.model_name, pattern)
        if len(hits) < config.min_keyword_articles:
            return store.Results(len(hits), None, params, [], [], [])
        seed = matching.seed(np.stack([embedding for _, embedding in hits]))
        distances = store.seed_distances(conn, run.checkpoint_ids, run.model_name, seed)
        hit_ids = {article_id for article_id, _ in hits}
        threshold = matching.threshold(
            [d for article_id, _, d in distances if article_id in hit_ids], config.seed_quantile
        )
        matched = [row for row in distances if row[0] in hit_ids or row[2] <= threshold]
        details = store.article_details(conn, [a for a, _, _ in matched], run.model_name)

    points = run.state.reduce(np.stack([details[a][0] for a, _, _ in matched]))
    matches = [
        Match(a, run.period_index[c], d, a in hit_ids, point, details[a][1])
        for (a, c, d), point in zip(matched, points, strict=True)
    ]
    states = history(
        matches, sorted(run.checkpoint_at), signal_config.window_periods, config.top_keywords
    )
    return store.Results(
        keyword_articles=len(hits),
        threshold=threshold,
        params=params,
        matches=[
            store.MatchRow(m.article_id, run.checkpoint_at[m.index], m.distance, m.keyword_hit)
            for m in matches
        ],
        states=[
            store.StateRow(
                run.checkpoint_at[s.period.index],
                s.period.article_count,
                s.window_articles,
                s.mean_distance,
                s.period.keywords,
            )
            for s in states
        ],
        signals=_signals(topic.id, run, matches, states, signal_config),
    )


def _signals(
    topic_id: int,
    run: _Run,
    matches: Sequence[Match],
    states: Sequence[UserTopicState],
    config: SignalConfig,
) -> list[store.SignalRow]:
    periods = [s.period for s in states]
    centroids = {p.index: p.centroid for p in periods}
    rows = []
    for signal in detect_topic(topic_id, periods, run.state.denstream.epsilon, config):
        if signal.signal_type not in SIGNAL_TYPES:
            continue
        candidates = [
            (m.article_id, m.point)
            for m in matches
            if signal.articles_from <= m.index <= signal.articles_to
        ]
        origin = centroids[signal.reference] if signal.signal_type == DRIFT else None
        ranked = rank_articles(candidates, centroids[signal.onset], config.top_articles, origin)
        rows.append(
            store.SignalRow(
                signal,
                run.checkpoint_at[signal.onset],
                run.checkpoint_at[signal.last],
                None if signal.reference is None else run.checkpoint_at[signal.reference],
                ranked,
            )
        )
    return rows
