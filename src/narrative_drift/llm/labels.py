"""Topic labels: a short name and a one-sentence description per topic, from its keywords and
the titles of its most central articles.

A topic is labelled at the first checkpoint where it has articles, and again at the first
checkpoint where its keywords have moved away from those its label was generated from. The
keywords already change only when the topic's vocabulary really shifts (hysteresis in the topic
model), so most topics need few labels. The label in effect at a checkpoint is the topic's
latest label at or before it.

Labels are stored per (checkpoint, topic) with the ledger row of the call that produced them.
Every run walks the whole run in period order and requests only the labels still missing, so
a run is resumable and running it again changes nothing. A topic whose request fails is not
requested again in the same run; the next run tries again.
"""

import logging
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from functools import partial

import sqlalchemy as sa

from narrative_drift.llm import store
from narrative_drift.llm.calls import CallReport, LLMRunError, call_and_store
from narrative_drift.llm.prompts import LABEL_VERSION, Label, label_prompt, parse_label
from narrative_drift.llm.providers import Provider
from narrative_drift.signals import store as signal_store

logger = logging.getLogger(__name__)

PURPOSE = "topic_label"


@dataclass(frozen=True)
class LabelConfig:
    prompt_keywords: int = 15
    prompt_titles: int = 8
    relabel_overlap: float = 0.5
    """A topic is labelled again once the Jaccard overlap between its keywords and those of its
    label falls below this."""


def needs_label(labelled: Sequence[str] | None, current: Sequence[str], min_overlap: float) -> bool:
    if labelled is None:
        return True
    old, new = set(labelled), set(current)
    return len(old & new) / len(old | new) < min_overlap


def _save(
    conn: sa.Connection,
    label: Label,
    call_id: int,
    *,
    checkpoint_id: int,
    topic_id: int,
    terms: list[str],
) -> None:
    store.insert_label(
        conn, checkpoint_id, topic_id, label.label, label.description, terms, call_id
    )


def run_labels(
    engine: sa.Engine,
    run_name: str,
    provider: Provider,
    config: LabelConfig = LabelConfig(),
    limit: int | None = None,
) -> CallReport:
    """Request and store the missing labels of a topic run, at most `limit` requests."""
    with engine.connect() as conn:
        run = signal_store.run_checkpoints(conn, run_name)
        if not run:
            raise LLMRunError(
                f"run {run_name!r} has no checkpoints; run `narrative-drift topics run` first"
            )
        ids = [checkpoint.id for checkpoint in run]
        states = signal_store.topic_rows(conn, ids)
        stored = store.stored_labels(conn, ids)
    by_checkpoint = defaultdict(list)
    for state in states:
        by_checkpoint[state.checkpoint_id].append(state)

    report = CallReport()
    labelled: dict[int, list[str]] = {}
    failed: set[int] = set()
    for checkpoint in run:
        for state in sorted(by_checkpoint[checkpoint.id], key=lambda s: s.topic_id):
            topic_id = state.topic_id
            if (checkpoint.id, topic_id) in stored:
                labelled[topic_id] = stored[checkpoint.id, topic_id]
                report.existing += 1
                continue
            terms = [term for term, _ in state.keywords[: config.prompt_keywords]]
            if state.retired or state.article_count == 0 or not terms or topic_id in failed:
                continue
            if not needs_label(labelled.get(topic_id), terms, config.relabel_overlap):
                continue
            if limit is not None and report.called >= limit:
                logger.info("stopped after %d requests (--limit)", limit)
                return report
            with engine.connect() as conn:
                titles = store.representative_titles(
                    conn, checkpoint.id, topic_id, config.prompt_titles
                )
            label = call_and_store(
                engine,
                provider,
                PURPOSE,
                LABEL_VERSION,
                label_prompt(terms, titles),
                parse_label,
                partial(_save, checkpoint_id=checkpoint.id, topic_id=topic_id, terms=terms),
                report,
                f"topic {topic_id} at {checkpoint.period_start}",
            )
            if label is None:
                failed.add(topic_id)
            else:
                labelled[topic_id] = terms
    return report
