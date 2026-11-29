"""Continuing a run with new days from its saved state: the daily update.

A run's checkpoints hold everything an update continues from. The latest one stores the
pickled topic model (the PCA projection, DenStream's micro-clusters and radius, the keyword
state and the topic IDs), and its parameters fix the period, the embedding model and the model
configuration. An update

1. processes the complete periods after the run's last one through the topic model, exactly as
   `topics run` would, up to the last day with prepared articles but not after yesterday (UTC),
   so a day still in progress is never cut off;
2. detects the signals of the new checkpoints;
3. recomputes the user topics whose results are older than the run's latest checkpoint or than
   their definition;
4. if asked, labels the new topics, interprets the new shifts, those of the user topics included
   (recomputing a user topic drops the interpretations of its shifts), and writes the briefings
   of the days after the run's last briefing (for a run without briefings, of the new days).

Every step processes only what is missing, so an update without new days changes nothing and an
interrupted one is completed by the next. A run continued this way has the same checkpoints,
signals and user-topic results as one computed over the whole range at once, provided its first
part covered the warm-up. An update refuses a run without checkpoints, or one whose stored
parameters differ from the current settings, since continuing it with other settings would mix
two models in one run.
"""

import logging
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta

import sqlalchemy as sa

from narrative_drift.llm import briefing_store
from narrative_drift.llm.briefing import run_briefings
from narrative_drift.llm.calls import CallReport
from narrative_drift.llm.interpret import run_interpretations, run_user_interpretations
from narrative_drift.llm.labels import run_labels
from narrative_drift.llm.providers import Provider
from narrative_drift.signals.detect import SIGNAL_TYPES, SignalConfig
from narrative_drift.signals.run import SignalReport, run_signals
from narrative_drift.topics import store as topic_store
from narrative_drift.topics.model import TopicModelConfig
from narrative_drift.topics.periods import Period
from narrative_drift.topics.run import RunReport, param_differences, run_params, run_topics
from narrative_drift.user_topics import store as user_topic_store
from narrative_drift.user_topics.run import SIGNAL_TYPES as USER_SIGNAL_TYPES
from narrative_drift.user_topics.run import (
    UserTopicConfig,
    UserTopicReport,
    result_params,
    run_user_topics,
)

logger = logging.getLogger(__name__)

LABEL, INTERPRET, BRIEFING = "label", "interpret", "briefing"
LLM_STEPS = (LABEL, INTERPRET, BRIEFING)
USER_INTERPRET = "interpret user topics"
"""Report key of the interpretations of user-topic shifts, requested by the interpret step."""


class UpdateError(Exception):
    """A run cannot be continued as requested."""


@dataclass
class UpdateReport:
    topics: RunReport
    signals: SignalReport
    user_topics: UserTopicReport
    last_day: date
    """Last day of the run's latest period after the update."""
    llm: dict[str, CallReport] = field(default_factory=dict)


def update_run(
    engine: sa.Engine,
    run_name: str,
    model_name: str,
    config: TopicModelConfig,
    signal_config: SignalConfig,
    user_topic_config: UserTopicConfig,
    until: date | None = None,
    provider: Provider | None = None,
    steps: tuple[str, ...] = (),
    limit: int | None = None,
) -> UpdateReport:
    """Continue `run_name` with the complete periods after its latest checkpoint up to `until`.

    `steps` are the LLM steps to run afterwards with `provider`, each stopping after `limit`
    requests.
    """
    if steps and provider is None:
        raise ValueError("the LLM steps need a provider")
    with engine.connect() as conn:
        latest = topic_store.latest_params(conn, run_name)
        ready = topic_store.ready_range(conn, model_name)
    if latest is None:
        raise UpdateError(
            f"run {run_name!r} has no saved state to continue; "
            f"start it with `narrative-drift topics run --run {run_name}`"
        )
    previous_end, stored = latest
    period = Period(stored["period"])
    differences = param_differences(stored, run_params(period, model_name, config))
    if differences:
        raise UpdateError(
            f"run {run_name!r} was computed with other settings ({'; '.join(differences)}); "
            "update it with the settings it was started with, or start a new run"
        )
    if until is None:
        yesterday = datetime.now(UTC).date() - timedelta(days=1)
        until = yesterday if ready is None else min(ready[1], yesterday)

    topics = run_topics(engine, run_name, period, model_name, config, until=until)
    logger.info(
        "topics: %d new periods (%d empty skipped), %d articles, %d outliers",
        topics.periods,
        topics.empty_periods,
        topics.articles,
        topics.outliers,
    )
    signals = run_signals(engine, run_name, signal_config)
    logger.info(
        "signals: %d new checkpoints, %s",
        signals.checkpoints,
        ", ".join(f"{signals.signals[t]} {t}" for t in SIGNAL_TYPES),
    )
    with engine.connect() as conn:
        stale = user_topic_store.stale_topics(
            conn, run_name, result_params(user_topic_config, signal_config)
        )
    user_topics = UserTopicReport()
    if stale:
        user_topics = run_user_topics(
            engine, run_name, user_topic_config, signal_config, topic_ids=stale
        )
    logger.info(
        "user topics: %d recomputed, %d matched articles, %d shifts",
        user_topics.topics,
        user_topics.matched,
        user_topics.signals.total(),
    )
    with engine.connect() as conn:
        end, _ = topic_store.latest_params(conn, run_name) or latest
    report = UpdateReport(topics, signals, user_topics, end - timedelta(days=1))

    if provider is None:
        return report
    if LABEL in steps:
        report.llm[LABEL] = run_labels(engine, run_name, provider, limit=limit)
    if INTERPRET in steps:
        report.llm[INTERPRET] = run_interpretations(
            engine, run_name, provider, SIGNAL_TYPES, limit=limit
        )
        report.llm[USER_INTERPRET] = run_user_interpretations(
            engine, run_name, provider, USER_SIGNAL_TYPES, limit=limit
        )
    if BRIEFING in steps:
        days = briefing_days(engine, run_name, previous_end)
        if days is None:
            report.llm[BRIEFING] = CallReport()
        else:
            report.llm[BRIEFING] = run_briefings(engine, run_name, provider, *days, limit=limit)
    for step, calls in report.llm.items():
        logger.info(
            "%s: %d stored, %d failed, %d already present, %d not eligible",
            step,
            calls.stored,
            calls.failed,
            calls.existing,
            calls.skipped,
        )
    return report


def briefing_days(engine: sa.Engine, run_name: str, new_from: date) -> tuple[date, date] | None:
    """First and last day to brief: from the day after the run's last briefing, or from
    `new_from` (the first day after the run's end before the update) when it has none, to the
    run's last day; None when there is no such day."""
    with engine.connect() as conn:
        periods = briefing_store.run_periods(conn, run_name)
        stored = briefing_store.stored_days(conn, [p.checkpoint_id for p in periods])
    since = max(stored) + timedelta(days=1) if stored else new_from
    until = periods[-1].end - timedelta(days=1)
    return (since, until) if since <= until else None
