"""One LLM request end to end: call, ledger row, parse, store."""

import logging
from collections.abc import Callable
from dataclasses import dataclass

import sqlalchemy as sa

from narrative_drift.llm.ledger import record_call
from narrative_drift.llm.prompts import InvalidReply
from narrative_drift.llm.providers import CallError, Provider

logger = logging.getLogger(__name__)


class LLMRunError(Exception):
    """Labels or interpretations cannot be generated for a run as requested."""


@dataclass
class CallReport:
    existing: int = 0
    """Already stored before this run, left as they are."""
    skipped: int = 0
    """Not eligible for a request."""
    called: int = 0
    stored: int = 0
    failed: int = 0


def call_and_store[T](
    engine: sa.Engine,
    provider: Provider,
    purpose: str,
    prompt_version: str,
    prompt: str,
    parse: Callable[[str], T],
    save: Callable[[sa.Connection, T, int], None],
    report: CallReport,
    what: str,
) -> T | None:
    """Send `prompt`, record the call in the ledger and save the parsed reply with its call ID.

    A failed request or an unusable reply is logged and counted, and the run goes on. A reply
    is recorded in the ledger even when it cannot be parsed, since it was paid for.
    """
    report.called += 1
    try:
        completion = provider.complete(prompt, prompt_version)
    except CallError as error:
        logger.warning("%s: %s", what, error)
        report.failed += 1
        return None
    try:
        parsed: T | None = parse(completion.content)
    except InvalidReply as error:
        logger.warning("%s: unusable reply: %s", what, error)
        parsed = None
    with engine.begin() as conn:
        call_id = record_call(conn, provider, purpose, prompt_version, completion)
        if parsed is not None:
            save(conn, parsed, call_id)
    if parsed is None:
        report.failed += 1
    else:
        report.stored += 1
    return parsed
