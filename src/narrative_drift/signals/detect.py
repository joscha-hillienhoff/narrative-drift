"""Shift signals of one topic, computed from its states at the checkpoints of a run.

The input is a topic's history: one `TopicPeriod` per checkpoint the topic appears in, indexed by
period number within the run, so a period without a checkpoint (no articles at all) is a gap.
Four signal types come out of it:

- `birth`: the first period of the topic;
- `death`: the period the model retired it;
- `volume`: the topic's article count deviates from its own trailing `window_periods` periods
  by a z-score of at least `volume_zscore_threshold` and by at least `volume_min_delta` articles;
- `drift`: the distance between the topic's centroid now and `window_periods` periods earlier
  exceeds the topic's own earlier distances at that lag by a z-score of at least
  `drift_zscore_threshold`.

A drift episode that stays above the threshold for consecutive periods is one signal: it starts
at its onset and its `last` period moves on while the episode lasts. Volume and drift need their
whole window without gaps; otherwise they are skipped for that period, never approximated with
an older one. A retired topic gets no volume or drift signal in its last period.

Everything here is pure: the caller loads the history and attaches the attributed articles.
"""

import dataclasses
import statistics
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

BIRTH = "birth"
DEATH = "death"
VOLUME = "volume"
DRIFT = "drift"
SIGNAL_TYPES = (BIRTH, DEATH, VOLUME, DRIFT)


@dataclass(frozen=True)
class SignalConfig:
    """Detection thresholds. Stored with every processed checkpoint, so results stay traceable."""

    window_periods: int = 7
    """Trailing periods of the volume baseline, and the lag of the centroid-drift distance."""
    volume_zscore_threshold: float = 2.0
    volume_stddev_floor: float = 0.5
    """Lower bound of the volume baseline's standard deviation, in articles."""
    volume_min_delta: float = 4.0
    """A volume signal also needs this many articles above or below the baseline mean."""
    drift_zscore_threshold: float = 2.0
    drift_min_history: int = 7
    """Earlier lag distances a topic needs before its drift is scored."""
    drift_stddev_floor: float = 0.05
    """Lower bound of the drift distances' standard deviation, as a fraction of the run's
    cluster radius epsilon. A topic without new articles keeps its centre, so its distances can
    all be zero."""
    drift_min_articles: int = 3
    """A drift signal also needs this many articles assigned to the topic within its lag."""
    top_keywords: int = 5
    """Attributed keywords per kind of change (entered, left, rose, fell)."""
    top_articles: int = 5

    def to_dict(self) -> dict[str, float | int]:
        return dataclasses.asdict(self)


@dataclass(frozen=True)
class TopicPeriod:
    """A topic's state at one checkpoint."""

    index: int
    """Period number within the run, counted from its first period."""
    article_count: int
    centroid: np.ndarray
    keywords: list[tuple[str, float]]
    """Displayed keywords with their c-TF-IDF weight, best first."""
    retired: bool


@dataclass(frozen=True)
class KeywordChange:
    term: str
    change: str
    """`entered` or `left` the keyword list, or stayed on it and `rose` or `fell` in weight."""
    weight_before: float | None
    weight_after: float | None
    rank_before: int | None
    rank_after: int | None


@dataclass
class Signal:
    topic_id: int
    signal_type: str
    onset: int
    """Period index the signal fired in."""
    last: int
    """Last period of a drift episode, moved on while it lasts; the onset for other signals."""
    score: float
    """Articles in the first period for a birth, over the topic's life for a death, the z-score
    for volume and drift."""
    reference: int | None = None
    """Period the keywords and centroid are compared with: the lag period for drift, the
    previous period for volume, the last period with articles for a death."""
    articles_from: int = 0
    """First period index whose articles are candidates for attribution (to `articles_to`)."""
    articles_to: int = 0
    details: dict[str, Any] = field(default_factory=dict)
    keywords: list[KeywordChange] = field(default_factory=list)


def keyword_changes(
    before: Sequence[tuple[str, float]], after: Sequence[tuple[str, float]], top_n: int
) -> list[KeywordChange]:
    """The keywords that changed most between two ranked keyword lists, `top_n` per kind.

    Terms only on one side `entered` or `left` and are ranked by their own weight; terms on both
    sides `rose` or `fell` and are ranked by their change in weight. Ties go by term.
    """
    old = {term: (weight, rank) for rank, (term, weight) in enumerate(before, start=1)}
    new = {term: (weight, rank) for rank, (term, weight) in enumerate(after, start=1)}
    common = old.keys() & new.keys()
    delta = {term: new[term][0] - old[term][0] for term in common}

    entered = sorted(new.keys() - old.keys(), key=lambda t: (-new[t][0], t))
    left = sorted(old.keys() - new.keys(), key=lambda t: (-old[t][0], t))
    rose = sorted((t for t in common if delta[t] > 0), key=lambda t: (-delta[t], t))
    fell = sorted((t for t in common if delta[t] < 0), key=lambda t: (delta[t], t))

    def change(term: str, kind: str) -> KeywordChange:
        weight_before, rank_before = old.get(term, (None, None))
        weight_after, rank_after = new.get(term, (None, None))
        return KeywordChange(term, kind, weight_before, weight_after, rank_before, rank_after)

    return [
        change(term, kind)
        for kind, terms in (("entered", entered), ("left", left), ("rose", rose), ("fell", fell))
        for term in terms[:top_n]
    ]


def volume_score(
    count: int, trailing: Sequence[int], config: SignalConfig
) -> tuple[float, float, float] | None:
    """z-score, mean and standard deviation of `count` against `trailing`, or None if no spike.

    The population standard deviation is used: the trailing counts are the topic's recent
    history in full, not a sample.
    """
    mean = statistics.fmean(trailing)
    stddev = statistics.pstdev(trailing)
    z_score = (count - mean) / max(stddev, config.volume_stddev_floor)
    if abs(z_score) < config.volume_zscore_threshold:
        return None
    if abs(count - mean) < config.volume_min_delta:
        return None
    return z_score, mean, stddev


def drift_score(
    distance: float, history: Sequence[float], epsilon: float, config: SignalConfig
) -> tuple[float, float, float] | None:
    """z-score, mean and standard deviation of `distance` against the topic's earlier lag
    distances, or None while there are fewer than `drift_min_history` of them."""
    if len(history) < config.drift_min_history:
        return None
    mean = statistics.fmean(history)
    stddev = statistics.pstdev(history)
    z_score = (distance - mean) / max(stddev, config.drift_stddev_floor * epsilon)
    return z_score, mean, stddev


def detect_topic(
    topic_id: int, history: Sequence[TopicPeriod], epsilon: float, config: SignalConfig
) -> list[Signal]:
    """Every signal of one topic over its history (in period order), by onset."""
    if not history:
        return []
    window = config.window_periods
    by_index = {period.index: period for period in history}
    first = history[0]
    signals = [
        Signal(
            topic_id,
            BIRTH,
            first.index,
            first.index,
            score=float(first.article_count),
            articles_from=first.index,
            articles_to=first.index,
            details={"articles": first.article_count},
            keywords=keyword_changes([], first.keywords, config.top_keywords),
        )
    ]
    distances: list[float] = []
    episode: Signal | None = None

    for period in history:
        if period.retired:
            signals.append(_death(topic_id, history, period, config))
            continue
        reference = by_index.get(period.index - window)
        if reference is None:
            continue

        trailing = [by_index[i] for i in range(reference.index, period.index) if i in by_index]
        if len(trailing) == window and (volume := _volume(topic_id, period, trailing, config)):
            signals.append(volume)

        distance = float(np.linalg.norm(period.centroid - reference.centroid))
        drift = drift_score(distance, distances, epsilon, config)
        distances.append(distance)
        recent = sum(
            by_index[i].article_count
            for i in range(reference.index + 1, period.index + 1)
            if i in by_index
        )
        if (
            drift is None
            or drift[0] < config.drift_zscore_threshold
            or recent < config.drift_min_articles
        ):
            episode = None
            continue
        if episode is not None:
            episode.last = period.index
            continue
        z_score, mean, stddev = drift
        episode = Signal(
            topic_id,
            DRIFT,
            period.index,
            period.index,
            score=z_score,
            reference=reference.index,
            articles_from=reference.index + 1,
            articles_to=period.index,
            details={"distance": distance, "mean": mean, "stddev": stddev, "articles": recent},
            keywords=keyword_changes(reference.keywords, period.keywords, config.top_keywords),
        )
        signals.append(episode)
    return sorted(signals, key=lambda s: (s.onset, SIGNAL_TYPES.index(s.signal_type)))


def _volume(
    topic_id: int, period: TopicPeriod, trailing: Sequence[TopicPeriod], config: SignalConfig
) -> Signal | None:
    volume = volume_score(period.article_count, [p.article_count for p in trailing], config)
    if volume is None:
        return None
    z_score, mean, stddev = volume
    previous = trailing[-1]
    return Signal(
        topic_id,
        VOLUME,
        period.index,
        period.index,
        score=z_score,
        reference=previous.index,
        articles_from=period.index,
        articles_to=period.index,
        details={
            "articles": period.article_count,
            "mean": mean,
            "stddev": stddev,
            "direction": "increase" if z_score > 0 else "decrease",
        },
        keywords=keyword_changes(previous.keywords, period.keywords, config.top_keywords),
    )


def _death(
    topic_id: int, history: Sequence[TopicPeriod], period: TopicPeriod, config: SignalConfig
) -> Signal:
    active = [p for p in history if p.article_count > 0 and p.index <= period.index]
    last_active = active[-1] if active else period
    return Signal(
        topic_id,
        DEATH,
        period.index,
        period.index,
        score=float(sum(p.article_count for p in history)),
        reference=last_active.index,
        articles_from=last_active.index,
        articles_to=last_active.index,
        details={
            "articles": sum(p.article_count for p in history),
            "periods": period.index - history[0].index + 1,
        },
        keywords=keyword_changes(period.keywords, [], config.top_keywords),
    )


@dataclass(frozen=True)
class RankedArticle:
    article_id: int
    distance: float
    """Distance to the topic's centroid at the signal's onset."""
    displacement: float | None
    """Drift only: how far the article lies along the drift, from the earlier centroid."""


def rank_articles(
    candidates: Sequence[tuple[int, np.ndarray]],
    centroid: np.ndarray,
    top_n: int,
    origin: np.ndarray | None = None,
) -> list[RankedArticle]:
    """The `top_n` candidate articles that explain a signal best.

    Without `origin`, the articles nearest `centroid`: the most typical ones of the topic. With
    `origin`, the centroid moved from `origin` to `centroid`, and the articles are ranked by
    their displacement along that direction, measured from `origin`: the ones that pulled the
    centroid furthest. Ties go to the lower article ID, so the order never depends on the input.
    """
    direction = None
    if origin is not None:
        movement = centroid - origin
        direction = movement / np.linalg.norm(movement)
    ranked = [
        RankedArticle(
            article_id,
            float(np.linalg.norm(vector - centroid)),
            None if direction is None else float((vector - origin) @ direction),
        )
        for article_id, vector in candidates
    ]
    if direction is None:
        ranked.sort(key=lambda a: (a.distance, a.article_id))
    else:
        ranked.sort(key=lambda a: (-a.displacement, a.article_id))
    return ranked[:top_n]
