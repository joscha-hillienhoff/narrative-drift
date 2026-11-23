"""Evaluation metrics, computed from plain records so they can be tested without a database.

- **Event recall.** A signal *detects* an event when its onset period overlaps the event's lag
  window, `[date + lag_min, date + lag_max]` in days, and one of the event's terms is among the
  signal's terms (the topic's keywords at the onset and the signal's attributed keywords). A
  term matches a keyword equal to it or a part of an underscore-joined keyword, so `altman`
  matches `sam_altman`. Recall is the share of the (non-negative) events detected, per signal
  type and by any type.
- **Signal rate.** Signals per topic-month: the run's signals of a type divided by the months
  its active topics were tracked (one topic for one period of 7 days counts 7 / 30.44 months).
  The check set is not exhaustive, so this is an upper bound of the false-alarm rate.
- **Keyword coherence.** Mean normalised pointwise mutual information (NPMI) of the pairs among
  a topic's top keywords, from their co-occurrence in the run's articles; from -1 (never
  together) through 0 (independent) to 1 (always together).
"""

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from itertools import combinations

from narrative_drift.evaluation.events import Event
from narrative_drift.signals.detect import SIGNAL_TYPES

ANY = "any"
DAYS_PER_MONTH = 365.25 / 12


@dataclass(frozen=True)
class LagWindow:
    min_days: int = 0
    max_days: int = 7

    def __post_init__(self) -> None:
        if self.min_days > self.max_days:
            raise ValueError("the lag window's minimum must not exceed its maximum")

    def __str__(self) -> str:
        return f"{self.min_days:+d} to {self.max_days:+d} days"


@dataclass(frozen=True)
class SignalRecord:
    id: int
    signal_type: str
    topic_id: int
    period_start: date
    period_end: date
    """Exclusive: the day after the onset period's last day."""
    terms: frozenset[str]


@dataclass(frozen=True)
class Detection:
    event: Event
    signals: tuple[SignalRecord, ...]
    """Signals that detect the event, earliest onset first."""

    def detected_by(self, signal_type: str) -> bool:
        return any(signal_type in (ANY, s.signal_type) for s in self.signals)


def term_matches(event_terms: Iterable[str], signal_terms: Iterable[str]) -> bool:
    signal_terms = list(signal_terms)
    return any(
        term == keyword or term in keyword.split("_")
        for term in event_terms
        for keyword in signal_terms
    )


def in_window(event_date: date, signal: SignalRecord, window: LagWindow) -> bool:
    first = event_date + timedelta(days=window.min_days)
    last = event_date + timedelta(days=window.max_days)
    return signal.period_start <= last and signal.period_end > first


def detect(
    events: Sequence[Event], signals: Sequence[SignalRecord], window: LagWindow
) -> list[Detection]:
    detections = []
    for event in events:
        hits = [
            s
            for s in signals
            if in_window(event.date, s, window) and term_matches(event.terms, s.terms)
        ]
        hits.sort(key=lambda s: (s.period_start, s.signal_type, s.topic_id))
        detections.append(Detection(event, tuple(hits)))
    return detections


@dataclass(frozen=True)
class Recall:
    detected: int
    total: int

    @property
    def value(self) -> float | None:
        return self.detected / self.total if self.total else None


def recall(detections: Sequence[Detection]) -> dict[str, Recall]:
    """Recall per signal type and by any type, over the non-negative events."""
    positives = [d for d in detections if not d.event.negative]
    return {
        signal_type: Recall(sum(d.detected_by(signal_type) for d in positives), len(positives))
        for signal_type in (*SIGNAL_TYPES, ANY)
    }


def recall_by_lag(
    events: Sequence[Event], signals: Sequence[SignalRecord], min_days: int, max_lags: Sequence[int]
) -> dict[str, list[float | None]]:
    """Recall per signal type for each maximum lag in `max_lags`."""
    curves: dict[str, list[float | None]] = {t: [] for t in (*SIGNAL_TYPES, ANY)}
    for max_days in max_lags:
        result = recall(detect(events, signals, LagWindow(min_days, max_days)))
        for signal_type, value in result.items():
            curves[signal_type].append(value.value)
    return curves


def signal_rates(
    signals: Sequence[SignalRecord], topic_months: float
) -> dict[str, tuple[int, float | None]]:
    """Signals and signals per topic-month, per signal type and in total."""
    counts = {t: sum(s.signal_type == t for s in signals) for t in SIGNAL_TYPES}
    counts[ANY] = len(signals)
    return {t: (n, n / topic_months if topic_months else None) for t, n in counts.items()}


def topic_months(active_topic_days: Iterable[int]) -> float:
    """Topic-months from the length in days of each (active topic, period) pair."""
    return sum(active_topic_days) / DAYS_PER_MONTH


def npmi(pair_count: int, count_a: int, count_b: int, documents: int) -> float:
    if pair_count == 0:
        return -1.0
    p_ab = pair_count / documents
    if p_ab == 1.0:
        return 1.0
    pmi = math.log(p_ab / ((count_a / documents) * (count_b / documents)))
    return pmi / -math.log(p_ab)


def keyword_coherence(
    topic_terms: Sequence[Sequence[str]], documents: Sequence[set[str]]
) -> list[float | None]:
    """Mean NPMI over the keyword pairs of each topic; None for fewer than two known terms.

    Terms that occur in no document are left out: their NPMI is undefined.
    """
    wanted = {term for terms in topic_terms for term in terms}
    postings: dict[str, set[int]] = {term: set() for term in wanted}
    for index, tokens in enumerate(documents):
        for term in tokens & wanted:
            postings[term].add(index)
    scores: list[float | None] = []
    for terms in topic_terms:
        known = [t for t in dict.fromkeys(terms) if postings.get(t)]
        pairs = [
            npmi(len(postings[a] & postings[b]), len(postings[a]), len(postings[b]), len(documents))
            for a, b in combinations(known, 2)
        ]
        scores.append(sum(pairs) / len(pairs) if pairs else None)
    return scores
