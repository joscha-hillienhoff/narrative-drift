"""Detecting the shift signals of a topic run, checkpoint by checkpoint.

Each processed checkpoint is committed with its signals and the detection parameters, so a run
is processed once and an interrupted one continues after its last committed checkpoint. A
checkpoint's signals depend only on that checkpoint and earlier ones, so processing a run in
several goes gives the same signals as processing it at once. Detection replays every topic's
whole history each time; only the checkpoints not yet processed are written.
"""

import logging
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import timedelta

import numpy as np
import sqlalchemy as sa

from narrative_drift.signals import store
from narrative_drift.signals.detect import (
    DRIFT,
    RankedArticle,
    Signal,
    SignalConfig,
    TopicPeriod,
    detect_topic,
    rank_articles,
)
from narrative_drift.topics.model import TopicModelState
from narrative_drift.topics.periods import Period, periods

logger = logging.getLogger(__name__)


class SignalRunError(Exception):
    """Signals cannot be detected for a run as requested."""


@dataclass
class SignalReport:
    checkpoints: int = 0
    signals: Counter = field(default_factory=Counter)


def run_signals(
    engine: sa.Engine, run_name: str, config: SignalConfig, recompute: bool = False
) -> SignalReport:
    """Detect and store the signals of every checkpoint of `run_name` not yet processed.

    With `recompute`, the run's stored signals are deleted first and every checkpoint is
    processed again, for example with changed parameters.
    """
    params = config.to_dict()
    report = SignalReport()
    with engine.connect() as conn:
        run = store.run_checkpoints(conn, run_name)
    if not run:
        raise SignalRunError(
            f"run {run_name!r} has no checkpoints; run `narrative-drift topics run` first"
        )
    ids = [checkpoint.id for checkpoint in run]
    if recompute:
        with engine.begin() as conn:
            store.delete_signals(conn, ids)
    with engine.connect() as conn:
        done = store.processed_params(conn, ids)
    if any(stored != params for stored in done.values()):
        raise SignalRunError(
            f"the signals of run {run_name!r} were detected with other parameters; "
            "use --recompute to replace them"
        )
    pending = [index for index, checkpoint in enumerate(run) if checkpoint.id not in done]
    if not pending:
        logger.info("all %d checkpoints of run %r are processed", len(run), run_name)
        return report

    period_index = _period_indices(run)
    with engine.connect() as conn:
        state = store.model_state(conn, run[-1].id)
        rows = store.topic_rows(conn, ids)
    histories: dict[int, list[TopicPeriod]] = {}
    for row in sorted(rows, key=lambda r: (r.topic_id, period_index[r.checkpoint_id])):
        histories.setdefault(row.topic_id, []).append(
            TopicPeriod(
                index=period_index[row.checkpoint_id],
                article_count=row.article_count,
                centroid=row.centroid,
                keywords=row.keywords,
                retired=row.retired,
            )
        )
    starting: dict[int, list[Signal]] = defaultdict(list)
    continuing: dict[int, list[Signal]] = defaultdict(list)
    for topic_id, history in histories.items():
        for signal in detect_topic(topic_id, history, state.denstream.epsilon, config):
            starting[signal.onset].append(signal)
            for index in range(signal.onset + 1, signal.last + 1):
                continuing[index].append(signal)

    checkpoint_at = {period_index[c.id]: c.id for c in run}
    model_name = run[0].params["embedding_model"]
    for position in pending:
        checkpoint_id = run[position].id
        index = period_index[checkpoint_id]
        with engine.begin() as conn:
            for signal in starting[index]:
                ranked = _attribute_articles(
                    conn, signal, histories, checkpoint_at, state, model_name, config
                )
                reference = None if signal.reference is None else checkpoint_at[signal.reference]
                store.insert_signal(conn, signal, checkpoint_id, reference, ranked)
                report.signals[signal.signal_type] += 1
            for signal in continuing[index]:
                store.extend_signal(conn, signal, checkpoint_at[signal.onset], checkpoint_id)
            store.mark_processed(conn, checkpoint_id, params)
        report.checkpoints += 1
    return report


def _period_indices(run: list[store.RunCheckpoint]) -> dict[int, int]:
    """Period number of each checkpoint, counted from the run's first period."""
    period = Period(run[0].params["period"])
    last_day = period.next_start(run[-1].period_start) - timedelta(days=1)
    numbers = {
        start: i for i, (start, _) in enumerate(periods(period, run[0].period_start, last_day))
    }
    return {checkpoint.id: numbers[checkpoint.period_start] for checkpoint in run}


def _attribute_articles(
    conn: sa.Connection,
    signal: Signal,
    histories: dict[int, list[TopicPeriod]],
    checkpoint_at: dict[int, int],
    state: TopicModelState,
    model_name: str,
    config: SignalConfig,
) -> list[RankedArticle]:
    """The best-explaining articles assigned to the topic in the signal's attribution window,
    in the run's PCA space: along the movement for a drift, nearest the centroid otherwise."""
    window = [
        checkpoint_at[i]
        for i in range(signal.articles_from, signal.articles_to + 1)
        if i in checkpoint_at
    ]
    candidates = store.candidate_articles(conn, window, signal.topic_id, model_name)
    if not candidates:
        return []
    reduced = state.reduce(np.stack([embedding for _, embedding in candidates]))
    centroids = {p.index: p.centroid for p in histories[signal.topic_id]}
    origin = centroids[signal.reference] if signal.signal_type == DRIFT else None
    points = [
        (article_id, point) for (article_id, _), point in zip(candidates, reduced, strict=True)
    ]
    return rank_articles(points, centroids[signal.onset], config.top_articles, origin)


def format_table(rows: list[store.ListedSignal], keywords_shown: int = 4) -> str:
    header = ("period", "until", "topic", "type", "score", "keywords", "top article")

    def score(row: store.ListedSignal) -> str:
        if row.signal_type in ("birth", "death"):
            return str(int(row.score))
        return f"{row.score:+.2f}"

    def terms(row: store.ListedSignal) -> str:
        signs = {"entered": "+", "rose": "+", "left": "-", "fell": "-"}
        return " ".join(f"{signs[change]}{term}" for change, term in row.keywords[:keywords_shown])

    def title(row: store.ListedSignal, width: int = 60) -> str:
        text = row.article_title or "-"
        return text if len(text) <= width else text[: width - 3] + "..."

    lines = [
        (
            row.period_start.isoformat(),
            row.last_period_start.isoformat() if row.last_period_start != row.period_start else "",
            str(row.topic_id),
            row.signal_type,
            score(row),
            terms(row),
            title(row),
        )
        for row in rows
    ]
    widths = [max(len(cell) for cell in column) for column in zip(header, *lines, strict=True)]
    numeric = {2, 4}
    return "\n".join(
        "  ".join(
            cell.rjust(width) if i in numeric else cell.ljust(width)
            for i, (cell, width) in enumerate(zip(cells, widths, strict=True))
        ).rstrip()
        for cells in (header, *lines)
    )
