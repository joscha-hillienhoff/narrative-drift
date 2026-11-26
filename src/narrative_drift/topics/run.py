"""Running the topic model period by period, resuming from a run's latest checkpoint.

A run is identified by its name and fixed by its parameters (period length, embedding model,
model configuration). Each processed period is committed with its checkpoint, so an
interrupted run continues after the last committed period. Periods without articles are
skipped. Articles added later to an already processed period are not picked up by that run.
"""

import logging
from dataclasses import dataclass
from datetime import date
from typing import Any

import numpy as np
import sqlalchemy as sa

from narrative_drift.topics import store
from narrative_drift.topics.model import (
    PeriodBatch,
    TopicModelConfig,
    TopicModelState,
    cold_start,
    process_period,
)
from narrative_drift.topics.periods import Period, periods

logger = logging.getLogger(__name__)


class TopicRunError(Exception):
    """A run cannot start or continue as requested."""


@dataclass
class RunReport:
    periods: int = 0
    empty_periods: int = 0
    articles: int = 0
    outliers: int = 0
    resumed_from: date | None = None


def run_params(period: Period, model_name: str, config: TopicModelConfig) -> dict[str, Any]:
    return {"period": period.value, "embedding_model": model_name, "config": config.to_dict()}


def param_differences(
    stored: dict[str, Any], current: dict[str, Any], prefix: str = ""
) -> list[str]:
    """Each parameter whose stored value differs from the current one, as `name: stored, now
    current`, nested names joined with dots."""
    differences = []
    for key in sorted(stored.keys() | current.keys()):
        old, new = stored.get(key), current.get(key)
        if isinstance(old, dict) and isinstance(new, dict):
            differences.extend(param_differences(old, new, f"{prefix}{key}."))
        elif old != new:
            differences.append(f"{prefix}{key}: {old!r}, now {new!r}")
    return differences


def _concat(batches: list[PeriodBatch]) -> PeriodBatch:
    return PeriodBatch(
        article_ids=[i for b in batches for i in b.article_ids],
        embeddings=np.concatenate([b.embeddings for b in batches if len(b)]),
        keyword_texts=[t for b in batches for t in b.keyword_texts],
    )


def run_topics(
    engine: sa.Engine,
    run_name: str,
    period: Period,
    model_name: str,
    config: TopicModelConfig,
    since: date | None = None,
    until: date | None = None,
) -> RunReport:
    """Process every complete period from the run's start (or its last checkpoint) to `until`.

    `since` and `until` default to the first and last day with articles that have keyword text
    and an embedding; `since` is rounded down to the start of its period. `since` only applies to
    a new run.
    """
    params = run_params(period, model_name, config)
    report = RunReport()
    with engine.connect() as conn:
        try:
            latest = store.latest_checkpoint(conn, run_name)
        except store.StateError as error:
            raise TopicRunError(
                f"the saved model state of run {run_name!r} cannot be loaded ({error}); "
                "start a new run under another name"
            ) from error
        ready = store.ready_range(conn, model_name)
    if ready is None:
        raise TopicRunError(
            f"no articles have both keyword text and an embedding from {model_name}; "
            "run `narrative-drift keywords` and `narrative-drift embed` first"
        )

    state: TopicModelState | None = None
    if latest is not None:
        if latest.params != params:
            changes = "; ".join(param_differences(latest.params, params))
            raise TopicRunError(
                f"run {run_name!r} was started with other parameters ({changes}); "
                "use a new run name to change them"
            )
        if since is not None:
            raise TopicRunError(
                f"run {run_name!r} exists and resumes after {latest.period_end.date()}; "
                "omit --since"
            )
        start = latest.period_end.date()
        state = latest.state
        report.resumed_from = start
    else:
        start = period.floor(since or ready[0])
    until = until or ready[1]

    todo = list(periods(period, start, until))
    if not todo:
        logger.info("no complete %s between %s and %s", period.value, start, until)
        return report
    with engine.connect() as conn:
        unready = store.count_unready(conn, model_name, todo[0][0], todo[-1][1])
    if unready:
        logger.warning(
            "%d articles in the range lack keyword text or an embedding and are left out", unready
        )

    loaded: dict[date, PeriodBatch] = {}
    if state is None:
        state = _warm_up(engine, model_name, config, todo, loaded)

    for start_day, end_day in todo:
        batch = loaded.pop(start_day, None)
        if batch is None:
            with engine.connect() as conn:
                batch = store.load_period(conn, model_name, start_day, end_day)
        if not len(batch):
            report.empty_periods += 1
            continue
        result = process_period(state, config, batch)
        with engine.begin() as conn:
            store.save_period(conn, run_name, start_day, end_day, params, state, result)
        outliers = sum(a.topic_id is None for a in result.assignments)
        active = sum(t.status == "active" for t in result.topics)
        logger.info(
            "%s: %d articles, %d active topics, %d outliers",
            start_day,
            len(batch),
            active,
            outliers,
        )
        report.periods += 1
        report.articles += len(batch)
        report.outliers += outliers
    return report


def _warm_up(
    engine: sa.Engine,
    model_name: str,
    config: TopicModelConfig,
    todo: list[tuple[date, date]],
    loaded: dict[date, PeriodBatch],
) -> TopicModelState:
    """Load the first periods until they hold `warmup_articles` articles and fit on them."""
    total = 0
    with engine.connect() as conn:
        for start_day, end_day in todo:
            batch = store.load_period(conn, model_name, start_day, end_day)
            loaded[start_day] = batch
            total += len(batch)
            if total >= config.warmup_articles:
                break
    if total == 0:
        raise TopicRunError(f"no articles to warm up on between {todo[0][0]} and {todo[-1][1]}")
    if total < config.warmup_articles:
        logger.warning(
            "only %d articles for a warm-up of %d; warming up on all of them",
            total,
            config.warmup_articles,
        )
    try:
        state = cold_start(config, _concat(list(loaded.values())))
    except ValueError as error:
        raise TopicRunError(f"cannot warm up a new run: {error}") from error
    logger.info(
        "warmed up on %d articles in %d periods: epsilon %.4f, %d terms",
        total,
        len(loaded),
        state.denstream.epsilon,
        len(state.vocabulary),
    )
    return state
