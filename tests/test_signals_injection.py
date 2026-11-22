"""A known shift injected into a synthetic stream, run through the streaming topic model.

Two invented themes produce articles every period. From `SHIFT_AT` on, the bakery theme moves
along a new embedding direction and its articles take up new words. Its topic must show one
centroid-drift signal within `MAX_LAG` periods of the shift, attributed to the new words and to
articles published after the shift. The same stream without the shift must show no drift. Some
seeds also let the shifted articles start a topic of their own, which is born, not drifting.
"""

from dataclasses import dataclass

import numpy as np
import pytest
from synthetic import SHIFT_THEMES, SHIFT_WORDS, shift_stream

from narrative_drift.signals.detect import (
    Signal,
    SignalConfig,
    TopicPeriod,
    detect_topic,
    rank_articles,
)
from narrative_drift.topics.model import (
    PeriodBatch,
    TopicModelConfig,
    TopicModelState,
    cold_start,
    process_period,
)

NEW_WORDS = set(SHIFT_WORDS)
PERIODS = 30
SHIFT_AT = 15
MAX_LAG = 3
SEEDS = range(6)
MODEL_CONFIG = TopicModelConfig(
    warmup_articles=80, pca_components=4, epsilon_percentile=30.0, fading_lambda=0.01
)
SIGNAL_CONFIG = SignalConfig(window_periods=4, drift_min_history=6)


@dataclass
class Stream:
    state: TopicModelState
    histories: dict[int, list[TopicPeriod]]
    assigned: dict[tuple[int, int], list[int]]
    """Article IDs by (period, topic)."""
    embeddings: dict[int, np.ndarray]
    bakery_topic: int


def run_stream(shifted: bool, seed: int = 3) -> Stream:
    batches = shift_stream(PERIODS, SHIFT_AT if shifted else None, seed=seed)
    warmup = batches[:2]
    state = cold_start(
        MODEL_CONFIG,
        PeriodBatch(
            [i for b in warmup for i in b.article_ids],
            np.concatenate([b.embeddings for b in warmup]),
            [t for b in warmup for t in b.keyword_texts],
        ),
    )
    histories: dict[int, list[TopicPeriod]] = {}
    assigned: dict[tuple[int, int], list[int]] = {}
    for index, period_batch in enumerate(batches):
        result = process_period(state, MODEL_CONFIG, period_batch)
        for topic in result.topics:
            histories.setdefault(topic.topic_id, []).append(
                TopicPeriod(
                    index,
                    topic.article_count,
                    np.array(topic.centroid),
                    topic.keywords,
                    topic.status == "retired",
                )
            )
        for assignment in result.assignments:
            if assignment.topic_id is not None:
                assigned.setdefault((index, assignment.topic_id), []).append(assignment.article_id)
    embeddings = {
        article_id: vector
        for b in batches
        for article_id, vector in zip(b.article_ids, b.embeddings, strict=True)
    }
    (bakery_topic,) = [
        topic_id
        for topic_id, history in histories.items()
        if history[0].index == 0 and "bread" in {term for term, _ in history[0].keywords}
    ]
    return Stream(state, histories, assigned, embeddings, bakery_topic)


def drift_signals(stream: Stream) -> dict[int, list[Signal]]:
    epsilon = stream.state.denstream.epsilon
    return {
        topic_id: [
            s
            for s in detect_topic(topic_id, history, epsilon, SIGNAL_CONFIG)
            if s.signal_type == "drift"
        ]
        for topic_id, history in stream.histories.items()
    }


@pytest.fixture(scope="module")
def shifted() -> Stream:
    return run_stream(shifted=True)


def test_each_theme_is_one_topic_throughout() -> None:
    stream = run_stream(shifted=False)
    assert len(stream.histories) == len(SHIFT_THEMES)
    assert all(len(history) == PERIODS for history in stream.histories.values())


@pytest.mark.parametrize("seed", SEEDS)
def test_a_stable_stream_has_no_drift(seed: int) -> None:
    stream = run_stream(shifted=False, seed=seed)
    assert drift_signals(stream) == {topic_id: [] for topic_id in stream.histories}


@pytest.mark.parametrize("seed", SEEDS)
def test_an_injected_shift_is_detected_once_within_the_lag(seed: int) -> None:
    stream = run_stream(shifted=True, seed=seed)
    signals = drift_signals(stream)
    (drift,) = signals.pop(stream.bakery_topic)
    assert SHIFT_AT <= drift.onset <= SHIFT_AT + MAX_LAG
    assert drift.score >= SIGNAL_CONFIG.drift_zscore_threshold
    # The episode runs on while the centroid catches up, but stays one signal.
    assert drift.last > drift.onset
    # Neither the weather topic nor a topic born from the shifted articles drifts.
    assert all(not other for other in signals.values())


def test_the_shift_is_attributed_to_the_new_words(shifted: Stream) -> None:
    (drift,) = drift_signals(shifted)[shifted.bakery_topic]
    entered = {k.term for k in drift.keywords if k.change == "entered"}
    assert entered and entered <= NEW_WORDS
    assert {k.term for k in drift.keywords if k.change == "left"} <= {"flour", "bakery", "crust"}


def test_the_shift_is_attributed_to_articles_after_it(shifted: Stream) -> None:
    (drift,) = drift_signals(shifted)[shifted.bakery_topic]
    candidates = [
        article_id
        for index in range(drift.articles_from, drift.articles_to + 1)
        for article_id in shifted.assigned.get((index, shifted.bakery_topic), [])
    ]
    reduced = shifted.state.reduce(np.stack([shifted.embeddings[i] for i in candidates]))
    centroids = {p.index: p.centroid for p in shifted.histories[shifted.bakery_topic]}
    ranked = rank_articles(
        list(zip(candidates, reduced, strict=True)),
        centroids[drift.onset],
        SIGNAL_CONFIG.top_articles,
        origin=centroids[drift.reference],
    )
    assert len(ranked) == SIGNAL_CONFIG.top_articles
    # Article IDs encode their period; the window also holds articles from before the shift.
    assert min(candidates) // 1000 < SHIFT_AT
    assert all(article.article_id // 1000 >= SHIFT_AT for article in ranked)
