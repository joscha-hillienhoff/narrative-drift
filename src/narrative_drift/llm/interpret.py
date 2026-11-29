"""Shift interpretations: what changed at a signal, in words, checked against the evidence.

Each signal type gets its own prompt, built from the signal's attribution only:

- `drift`: the keyword changes and the articles that moved the topic; the model summarises the
  topic before and after and classifies the shift as a `content_shift` (a new event or subject)
  or a `narrative_shift` (the same subject, framed differently);
- `volume`: the keyword changes and the period's articles; the model may also answer
  `volume_change`, more or less coverage of the same subject;
- `birth`: the new topic's keywords and first articles;
- `death`: the topic's last keywords, lifespan and article counts, and no articles, since the
  evidence of a death is an absence.

Drift, volume and birth replies also name, for every keyword in the prompt, the articles that
discuss it. Those claims are checked against the articles' keyword tokens (`grounding`), and the
result is stored with the interpretation.

Births within `birth_buffer_days` of the run's first period are skipped: at the start of a run
every topic is new, whether or not its story is. A drift without attributed articles is skipped
too: there is nothing to interpret or to check the reply against.

The volume and drift signals of user topics are interpreted the same way, with their own
prompts: a user topic has no label, so its name, description and keywords stand in for it, and
the top keywords of its articles in the compared periods show what it covered before and after.
Their interpretations are stored apart and deleted with their signal, so recomputing or changing
a user topic drops them.

Each signal is interpreted once; running again requests only the signals still missing, unless
the interpretations are regenerated, which replaces each stored one once its new reply is
stored.
"""

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial
from typing import Any

import sqlalchemy as sa

from narrative_drift.llm import prompts, store
from narrative_drift.llm.calls import CallReport, LLMRunError, call_and_store
from narrative_drift.llm.grounding import assess
from narrative_drift.llm.prompts import Interpretation, PromptArticle
from narrative_drift.llm.providers import Provider
from narrative_drift.signals import store as signal_store
from narrative_drift.signals.detect import BIRTH, DEATH, DRIFT, VOLUME

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class InterpretConfig:
    article_chars: int = 1500
    """Characters of each article's cleaned text in a prompt."""
    prompt_keywords: int = 10
    """Topic keywords shown for a birth or death, and as the topic context without a label."""
    birth_buffer_days: int = 60
    death_trend_periods: int = 8
    grounding_threshold: float = 0.8
    """Term coverage below this is flagged as low grounding."""


@dataclass(frozen=True)
class _Request:
    prompt_version: str
    prompt: str
    parse: Callable[[str], Interpretation]
    terms: list[str]
    articles: list[store.SignalArticle]


def _prompt_articles(articles: Sequence[store.SignalArticle]) -> list[PromptArticle]:
    return [PromptArticle(a.rank, a.title, a.text) for a in articles]


def _request(
    conn: sa.Connection,
    run_name: str,
    signal: store.PendingSignal,
    first_period_days: int,
    config: InterpretConfig,
) -> _Request | None:
    """The prompt for a signal, or None when the signal is not interpreted."""
    if signal.signal_type == BIRTH:
        if first_period_days <= config.birth_buffer_days:
            return None
        articles = store.attributed_articles(conn, signal.id, config.article_chars)
        terms = store.topic_keywords(
            conn, signal.checkpoint_id, signal.topic_id, config.prompt_keywords
        )
        ranks = {a.rank for a in articles}
        return _Request(
            prompts.BIRTH_VERSION,
            prompts.birth_prompt(terms, _prompt_articles(articles)),
            partial(prompts.parse_birth, terms=terms, ranks=ranks),
            terms,
            articles,
        )

    if signal.signal_type == DEATH:
        reference = signal.reference_checkpoint_id
        if reference is None:
            return None
        history = store.topic_history(conn, run_name, signal.topic_id, signal.checkpoint_id)
        keywords = store.topic_keywords(conn, reference, signal.topic_id, config.prompt_keywords)
        last_with_articles = [period for period, count in history if count > 0][-1]
        return _Request(
            prompts.DEATH_VERSION,
            prompts.death_prompt(
                keywords,
                history[0][0],
                last_with_articles,
                history[-config.death_trend_periods :],
            ),
            prompts.parse_death,
            [],
            [],
        )

    keywords = store.keyword_lists(conn, signal.id)
    articles = store.attributed_articles(conn, signal.id, config.article_chars)
    if signal.signal_type == DRIFT and not articles:
        return None
    context = store.topic_context(
        conn,
        run_name,
        signal.reference_checkpoint_id or signal.checkpoint_id,
        signal.topic_id,
        config.prompt_keywords,
    )
    terms = keywords.terms()
    ranks = {a.rank for a in articles}
    if signal.signal_type == VOLUME:
        return _Request(
            prompts.VOLUME_VERSION,
            prompts.volume_prompt(
                context, signal.details["direction"], keywords, _prompt_articles(articles)
            ),
            partial(prompts.parse_volume, terms=terms, ranks=ranks),
            terms,
            articles,
        )
    return _Request(
        prompts.DRIFT_VERSION,
        prompts.drift_prompt(context, keywords, _prompt_articles(articles)),
        partial(prompts.parse_drift, terms=terms, ranks=ranks),
        terms,
        articles,
    )


def _user_request(
    conn: sa.Connection, signal: store.PendingUserSignal, config: InterpretConfig
) -> _Request | None:
    """The prompt for a user topic's signal, or None when the signal is not interpreted."""
    keywords = store.keyword_lists(conn, signal.id, user=True)
    articles = store.attributed_articles(conn, signal.id, config.article_chars, user=True)
    if signal.signal_type == DRIFT and not articles:
        return None
    topic = store.user_topic_context(conn, signal.user_topic_id)
    reference = signal.reference_checkpoint_id
    before = (
        []
        if reference is None
        else store.user_topic_keywords(
            conn, signal.user_topic_id, reference, config.prompt_keywords
        )
    )
    after = store.user_topic_keywords(
        conn, signal.user_topic_id, signal.checkpoint_id, config.prompt_keywords
    )
    terms = keywords.terms()
    ranks = {a.rank for a in articles}
    if signal.signal_type == VOLUME:
        return _Request(
            prompts.USER_VOLUME_VERSION,
            prompts.user_volume_prompt(
                topic,
                signal.details["direction"],
                before,
                after,
                keywords,
                _prompt_articles(articles),
            ),
            partial(prompts.parse_volume, terms=terms, ranks=ranks),
            terms,
            articles,
        )
    return _Request(
        prompts.USER_DRIFT_VERSION,
        prompts.user_drift_prompt(topic, before, after, keywords, _prompt_articles(articles)),
        partial(prompts.parse_drift, terms=terms, ranks=ranks),
        terms,
        articles,
    )


def _save(
    conn: sa.Connection,
    parsed: Interpretation,
    call_id: int,
    *,
    signal_id: int,
    request: _Request,
    threshold: float,
    user: bool = False,
) -> None:
    if user and not store.lock_user_signal(conn, signal_id):
        logger.info("user-topic signal %d was recomputed meanwhile; reply not stored", signal_id)
        return
    article_ids = {a.rank: a.article_id for a in request.articles}
    texts = {
        "summary": parsed.summary,
        "before_summary": parsed.before_summary,
        "after_summary": parsed.after_summary,
        "classification": parsed.classification,
        "justification": parsed.justification,
    }
    # Only the texts of the signal type: the interpretations of user topics have no summary.
    values: dict[str, Any] = {name: text for name, text in texts.items() if text is not None}
    if parsed.term_claims is not None:
        grounding = assess(
            request.terms,
            {(term, article_ids[rank]) for term, rank in parsed.term_claims},
            {a.article_id: a.keyword_text for a in request.articles},
            threshold,
        )
        values |= {
            "term_coverage": grounding.coverage,
            "coverage_disagreements": grounding.disagreements,
            "low_grounding": grounding.low,
            "grounding": grounding.terms,
        }
    summaries = {article_ids[rank]: text for rank, text in (parsed.article_summaries or {}).items()}
    store.insert_interpretation(conn, signal_id, values, summaries, call_id, user=user)


def _require_run(conn: sa.Connection, run_name: str) -> None:
    if not signal_store.run_checkpoints(conn, run_name):
        raise LLMRunError(
            f"run {run_name!r} has no checkpoints; run `narrative-drift topics run` first"
        )


def run_interpretations(
    engine: sa.Engine,
    run_name: str,
    provider: Provider,
    signal_types: Sequence[str],
    config: InterpretConfig = InterpretConfig(),
    limit: int | None = None,
    regenerate: bool = False,
) -> CallReport:
    """Request and store the missing interpretations of a run's signals of the given types;
    with `regenerate`, those already stored too."""
    with engine.connect() as conn:
        _require_run(conn, run_name)
        existing, pending = store.pending_signals(conn, run_name, signal_types, regenerate)
        first = store.first_period(conn, run_name)
    report = CallReport(existing=existing)
    for signal in pending:
        with engine.connect() as conn:
            request = _request(conn, run_name, signal, (signal.period_start - first).days, config)
        if request is None:
            report.skipped += 1
            continue
        if limit is not None and report.called >= limit:
            logger.info("stopped after %d requests (--limit)", limit)
            break
        call_and_store(
            engine,
            provider,
            f"interpret_{signal.signal_type}",
            request.prompt_version,
            request.prompt,
            request.parse,
            partial(
                _save, signal_id=signal.id, request=request, threshold=config.grounding_threshold
            ),
            report,
            f"{signal.signal_type} of topic {signal.topic_id} at {signal.period_start}",
        )
    return report


def run_user_interpretations(
    engine: sa.Engine,
    run_name: str,
    provider: Provider,
    signal_types: Sequence[str],
    config: InterpretConfig = InterpretConfig(),
    limit: int | None = None,
    regenerate: bool = False,
) -> CallReport:
    """Request and store the missing interpretations of a run's user-topic signals of the given
    types (`volume`, `drift`); with `regenerate`, those already stored too."""
    with engine.connect() as conn:
        _require_run(conn, run_name)
        existing, pending = store.pending_user_signals(conn, run_name, signal_types, regenerate)
    report = CallReport(existing=existing)
    for signal in pending:
        with engine.connect() as conn:
            request = _user_request(conn, signal, config)
        if request is None:
            report.skipped += 1
            continue
        if limit is not None and report.called >= limit:
            logger.info("stopped after %d requests (--limit)", limit)
            break
        call_and_store(
            engine,
            provider,
            f"interpret_user_{signal.signal_type}",
            request.prompt_version,
            request.prompt,
            request.parse,
            partial(
                _save,
                signal_id=signal.id,
                request=request,
                threshold=config.grounding_threshold,
                user=True,
            ),
            report,
            f"{signal.signal_type} of user topic {signal.user_topic_id} at {signal.period_start}",
        )
    return report
