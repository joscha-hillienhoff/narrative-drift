"""Daily briefings: one short LLM-written account per run and day of what the news covered.

The briefing of a day is built from three inputs, all read from the run:

- the day's most active topics, by the articles published that day, each with the headlines of
  its articles nearest the topic's centre (real headlines, not summaries);
- the interpreted shifts whose onset period overlaps the trailing window of `window_days` days
  ending on the day, with their interpretation (before and after for a drift or volume signal,
  the summary for a birth or death); signals without an interpretation are left out;
- the day's outlier articles, the articles the topic model assigned to no topic.

The articles of a day are those the checkpoint whose period contains the day processed, so a
day is briefed once its period has a checkpoint. Every input has a reference in the prompt
(`[T1]`, `[S1]`, `[O1]`), and the reply lists the references of the inputs it mentions. A
reference the prompt did not contain is dropped and counted, and a briefing that names one, or
names none of its inputs at all, is flagged as low grounding. The inputs are stored with the
briefing, so the text can be read next to the topics, shifts and articles it was written from.

Each day is briefed once; running again requests only the days still missing, unless the
briefings are regenerated, which replaces each stored briefing once its new reply is stored.
"""

import logging
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import date, timedelta
from functools import partial

import sqlalchemy as sa

from narrative_drift.llm import briefing_store as store
from narrative_drift.llm.calls import CallReport, LLMRunError, call_and_store
from narrative_drift.llm.prompts import (
    BRIEFING_VERSION,
    OUTLIER_REF,
    SHIFT_REF,
    TOPIC_REF,
    Briefing,
    BriefingInput,
    BriefingOutlier,
    BriefingShift,
    BriefingTopic,
    briefing_prompt,
    parse_briefing,
)
from narrative_drift.llm.providers import Provider

logger = logging.getLogger(__name__)

PURPOSE = "daily_briefing"


@dataclass(frozen=True)
class BriefingConfig:
    top_topics: int = 6
    titles_per_topic: int = 3
    window_days: int = 7
    """Days of shifts a briefing covers, ending on its day."""
    synthesis_threshold: int = 3
    """From this many shifts on, the model is asked to synthesise them rather than list them."""
    outlier_cap: int = 40
    """Outlier headlines shown at most; the prompt still states the day's total."""
    name_keywords: int = 5
    """Keywords naming a topic that has no label yet."""


@dataclass(frozen=True)
class _Request:
    briefing: BriefingInput
    items: list[store.Item]
    prompt: str


def days(periods: list[store.RunPeriod], since: date, until: date) -> Iterator[tuple[date, int]]:
    """(day, checkpoint) for every day from `since` to `until` inside a checkpoint's period."""
    for period in periods:
        day = max(period.start, since)
        while day < period.end and day <= until:
            yield day, period.checkpoint_id
            day += timedelta(days=1)


def _request(
    conn: sa.Connection, run_name: str, checkpoint_id: int, day: date, config: BriefingConfig
) -> _Request | None:
    """The prompt for a day, or None when no article of the run was published on it."""
    counts = store.day_counts(conn, checkpoint_id, day)
    if counts.articles == 0:
        return None
    active = counts.per_topic[: config.top_topics]
    shifts = store.window_shifts(conn, run_name, day - timedelta(days=config.window_days - 1), day)
    outliers = store.outliers(conn, checkpoint_id, day, config.outlier_cap)
    names = store.topic_names(
        conn,
        run_name,
        checkpoint_id,
        sorted({t for t, _ in active} | {s.topic_id for s in shifts}),
        config.name_keywords,
    )
    briefing = BriefingInput(
        day=day,
        window_days=config.window_days,
        article_count=counts.articles,
        outlier_count=counts.outliers,
        topic_count=len(counts.per_topic),
        topics=[
            BriefingTopic(
                rank,
                names[topic_id],
                n,
                store.topic_titles(conn, checkpoint_id, topic_id, day, config.titles_per_topic),
            )
            for rank, (topic_id, n) in enumerate(active, start=1)
        ],
        shifts=[
            BriefingShift(
                rank,
                names[s.topic_id],
                s.signal_type,
                s.period_start,
                classification=s.classification,
                direction=s.details.get("direction"),
                before=s.before_summary,
                after=s.after_summary,
                summary=s.summary,
            )
            for rank, s in enumerate(shifts, start=1)
        ],
        outliers=[
            BriefingOutlier(rank, title) for rank, (_, title) in enumerate(outliers, start=1)
        ],
    )
    items = (
        [
            store.Item(store.TOPIC, rank, False, topic_id=topic_id, article_count=n)
            for rank, (topic_id, n) in enumerate(active, start=1)
        ]
        + [
            store.Item(store.SHIFT, rank, False, signal_id=s.signal_id)
            for rank, s in enumerate(shifts, start=1)
        ]
        + [
            store.Item(store.OUTLIER, rank, False, article_id=article_id)
            for rank, (article_id, _) in enumerate(outliers, start=1)
        ]
    )
    return _Request(briefing, items, briefing_prompt(briefing, config.synthesis_threshold))


_PREFIXES = {store.TOPIC: TOPIC_REF, store.SHIFT: SHIFT_REF, store.OUTLIER: OUTLIER_REF}


def _save(
    conn: sa.Connection,
    parsed: Briefing,
    call_id: int,
    *,
    checkpoint_id: int,
    request: _Request,
) -> None:
    items = [
        store.Item(
            item.kind,
            item.rank,
            f"{_PREFIXES[item.kind]}{item.rank}" in parsed.references,
            item.topic_id,
            item.signal_id,
            item.article_id,
            item.article_count,
        )
        for item in request.items
    ]
    values = {
        "headline": parsed.headline,
        "news_overview": parsed.news_overview,
        "shifts_summary": parsed.shifts_summary,
        "outliers_summary": parsed.outliers_summary,
        "article_count": request.briefing.article_count,
        "outlier_count": request.briefing.outlier_count,
        "unknown_references": parsed.unknown_references,
        "low_grounding": parsed.unknown_references > 0 or not parsed.references,
    }
    store.replace_briefing(conn, checkpoint_id, request.briefing.day, values, items, call_id)


def run_briefings(
    engine: sa.Engine,
    run_name: str,
    provider: Provider,
    since: date | None = None,
    until: date | None = None,
    config: BriefingConfig = BriefingConfig(),
    regenerate: bool = False,
    limit: int | None = None,
) -> CallReport:
    """Request and store the missing briefings of a run from `since` to `until`.

    Both default to the first and last day of the run's latest checkpoint. With `regenerate`,
    briefings already stored in the range are requested again and replaced.
    """
    with engine.connect() as conn:
        periods = store.run_periods(conn, run_name)
        if not periods:
            raise LLMRunError(
                f"run {run_name!r} has no checkpoints; run `narrative-drift topics run` first"
            )
        stored = store.stored_days(conn, [p.checkpoint_id for p in periods])
    since = since or periods[-1].start
    until = until or periods[-1].end - timedelta(days=1)
    report = CallReport()
    for day, checkpoint_id in days(periods, since, until):
        if day in stored and not regenerate:
            report.existing += 1
            continue
        with engine.connect() as conn:
            request = _request(conn, run_name, checkpoint_id, day, config)
        if request is None:
            report.skipped += 1
            continue
        if limit is not None and report.called >= limit:
            logger.info("stopped after %d requests (--limit)", limit)
            break
        call_and_store(
            engine,
            provider,
            PURPOSE,
            BRIEFING_VERSION,
            request.prompt,
            partial(parse_briefing, references=request.briefing.references()),
            partial(_save, checkpoint_id=checkpoint_id, request=request),
            report,
            f"briefing of {day}",
        )
    return report
