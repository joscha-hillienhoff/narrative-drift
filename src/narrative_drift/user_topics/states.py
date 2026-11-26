"""A user topic's state at each checkpoint of a run, from its matched articles.

The state at a period covers the articles matched in the trailing window of `window` periods up
to it (the period itself included), the same window shift detection compares over: the centroid
of their embeddings in the run's PCA space, their mean distance to the seed and their keywords.
`article_count` counts the period's own matches only. A period of the run in which no article
matched is a known zero, not a gap: the user topic exists from its first match on and is followed
through every later checkpoint. While its window is empty it keeps its last centroid and keywords,
as a topic without new articles keeps its centre. Everything here is pure.
"""

import statistics
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from narrative_drift.signals.detect import TopicPeriod
from narrative_drift.user_topics.keywords import rank_keywords


@dataclass(frozen=True)
class Match:
    """An article matched to a user topic."""

    article_id: int
    index: int
    """Period number of the checkpoint the article belongs to."""
    distance: float
    """Cosine distance of its embedding to the seed."""
    keyword_hit: bool
    point: np.ndarray
    """Its embedding in the run's PCA space."""
    text: str
    """Its keyword text, empty when there is none."""


@dataclass(frozen=True)
class UserTopicState:
    period: TopicPeriod
    """The state as shift detection reads it."""
    window_articles: int
    mean_distance: float | None
    """Mean distance of the window's articles to the seed; None while the window is empty."""


def history(
    matches: Sequence[Match], indices: Sequence[int], window: int, top_keywords: int
) -> list[UserTopicState]:
    """The states at the given period numbers (the run's checkpoints, ascending) from the first
    period with a match on; nothing without matches."""
    if not matches:
        return []
    by_index: dict[int, list[Match]] = defaultdict(list)
    for match in matches:
        by_index[match.index].append(match)
    first = min(by_index)
    centroid: np.ndarray | None = None
    keywords: list[tuple[str, float]] = []
    states = []
    for index in indices:
        if index < first:
            continue
        in_window = [m for i in range(index - window + 1, index + 1) for m in by_index.get(i, [])]
        mean_distance = None
        if in_window:
            centroid = np.mean([m.point for m in in_window], axis=0)
            keywords = rank_keywords([m.text for m in in_window], top_keywords)
            mean_distance = statistics.fmean(m.distance for m in in_window)
        assert centroid is not None  # the first period has a match
        states.append(
            UserTopicState(
                TopicPeriod(index, len(by_index.get(index, [])), centroid, keywords, retired=False),
                len(in_window),
                mean_distance,
            )
        )
    return states
