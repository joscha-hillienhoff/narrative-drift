import numpy as np
import pytest

from narrative_drift.signals.detect import (
    KeywordChange,
    RankedArticle,
    SignalConfig,
    TopicPeriod,
    detect_topic,
    drift_score,
    keyword_changes,
    rank_articles,
    volume_score,
)

CONFIG = SignalConfig(window_periods=3, drift_min_history=3)
EPSILON = 1.0
KEYWORDS = [("bread", 0.5), ("oven", 0.3)]


def period(
    index: int,
    count: int = 10,
    x: float = 0.0,
    keywords: list[tuple[str, float]] = KEYWORDS,
    retired: bool = False,
) -> TopicPeriod:
    return TopicPeriod(index, count, np.array([x, 0.0]), keywords, retired)


def signals(history: list[TopicPeriod], config: SignalConfig = CONFIG) -> list[tuple]:
    return [(s.signal_type, s.onset, s.last) for s in detect_topic(7, history, EPSILON, config)]


def wobble(n: int, start: int = 0) -> list[float]:
    """Centroid positions that move by 0.1 or 0.2 per period: a steady drift distance."""
    xs = [0.0]
    for i in range(n - 1):
        xs.append(xs[-1] + (0.1 if (start + i) % 2 else 0.2))
    return xs


# Lifecycle


def test_a_topic_is_born_in_its_first_period() -> None:
    history = [period(4, count=6), period(5)]
    (birth,) = detect_topic(7, history, EPSILON, CONFIG)
    assert (birth.signal_type, birth.onset, birth.score) == ("birth", 4, 6.0)
    assert [k.change for k in birth.keywords] == ["entered", "entered"]
    assert (birth.articles_from, birth.articles_to) == (4, 4)


def test_a_retired_topic_dies_with_its_lifetime_articles() -> None:
    history = [period(0, count=5), period(1, count=3), period(2, count=0, retired=True)]
    death = detect_topic(7, history, EPSILON, CONFIG)[-1]
    assert (death.signal_type, death.onset, death.score) == ("death", 2, 8.0)
    assert death.details == {"articles": 8, "periods": 3}
    # Attributed to the last period that still had articles; its keywords left.
    assert (death.reference, death.articles_from, death.articles_to) == (1, 1, 1)
    assert {k.change for k in death.keywords} == {"left"}


def test_a_topic_retired_in_its_first_period_is_born_and_dies() -> None:
    assert signals([period(0, retired=True)]) == [("birth", 0, 0), ("death", 0, 0)]


# Volume


def test_volume_spike_needs_the_z_score_and_the_absolute_delta() -> None:
    assert volume_score(20, [10, 10, 10], CONFIG) == pytest.approx((20.0, 10.0, 0.0))
    # z = 3 / 0.5 = 6 passes, but 3 articles above the mean is below the minimum delta of 4.
    assert volume_score(13, [10, 10, 10], CONFIG) is None
    # 6 articles above the mean, but the baseline varies too much: z = 6 / 4.08 < 2.
    assert volume_score(16, [5, 10, 15], CONFIG) is None
    z_score, _, _ = volume_score(2, [10, 10, 10], CONFIG)
    assert z_score < 0


def test_volume_signal_compares_with_the_trailing_window() -> None:
    history = [period(i, count=10) for i in range(4)] + [period(4, count=30)]
    volume = [s for s in detect_topic(7, history, EPSILON, CONFIG) if s.signal_type == "volume"]
    assert len(volume) == 1
    assert volume[0].onset == 4
    assert volume[0].details["direction"] == "increase"
    assert volume[0].reference == 3  # keywords compared with the previous period


def test_volume_is_skipped_when_the_window_has_a_gap() -> None:
    # Period 2 has no checkpoint: the window of period 4 (1 to 3) is incomplete.
    history = [period(0), period(1), period(3), period(4, count=30)]
    assert ("volume", 4, 4) not in signals(history)


def test_no_volume_or_drift_signal_in_the_period_a_topic_dies() -> None:
    history = [period(i, count=10) for i in range(6)] + [period(6, count=0, x=9, retired=True)]
    assert signals(history) == [("birth", 0, 0), ("death", 6, 6)]


# Centroid drift


def test_drift_is_scored_against_the_topics_own_lag_distances() -> None:
    assert drift_score(0.5, [0.1, 0.2], EPSILON, CONFIG) is None  # history too short
    z_score, mean, stddev = drift_score(0.5, [0.1, 0.2, 0.3], EPSILON, CONFIG)
    assert mean == pytest.approx(0.2)
    assert z_score == pytest.approx(0.3 / stddev)
    # Without movement the distances are all zero; the floor keeps the z-score finite.
    z_score, _, _ = drift_score(0.2, [0.0, 0.0, 0.0], EPSILON, CONFIG)
    assert z_score == pytest.approx(0.2 / (CONFIG.drift_stddev_floor * EPSILON))


def test_a_drift_episode_yields_one_signal_from_its_onset() -> None:
    # Steady movement, then three periods of large jumps, then steady again.
    xs = wobble(10)
    xs += [xs[-1] + 2.0 * (i + 1) for i in range(3)]
    xs += [xs[-1] + step for step in (0.1, 0.2, 0.1, 0.2, 0.1, 0.2, 0.1, 0.2)]
    history = [period(i, x=x) for i, x in enumerate(xs)]
    drift = [s for s in detect_topic(7, history, EPSILON, CONFIG) if s.signal_type == "drift"]
    assert len(drift) == 1
    (episode,) = drift
    assert episode.onset == 10
    assert episode.last > episode.onset
    assert episode.score >= CONFIG.drift_zscore_threshold
    assert episode.reference == 10 - CONFIG.window_periods
    assert (episode.articles_from, episode.articles_to) == (8, 10)


def test_drift_after_a_quiet_period_is_a_new_episode() -> None:
    xs = wobble(10)
    xs += [xs[-1] + 3.0]
    xs += [xs[-1] + step for step in (0.1, 0.2, 0.1, 0.2, 0.1, 0.2, 0.1, 0.2)]
    # The first jump is now part of the topic's history, so the second must be larger.
    xs += [xs[-1] + 9.0]
    history = [period(i, x=x) for i, x in enumerate(xs)]
    drift = [s for s in detect_topic(7, history, EPSILON, CONFIG) if s.signal_type == "drift"]
    assert [s.onset for s in drift] == [10, 19]


def test_a_steady_topic_has_no_drift() -> None:
    history = [period(i, x=x) for i, x in enumerate(wobble(30))]
    assert signals(history) == [("birth", 0, 0)]


def test_a_centroid_moving_less_than_usual_is_no_drift() -> None:
    xs = wobble(10)
    xs += [xs[-1]] * 3
    history = [period(i, x=x) for i, x in enumerate(xs)]
    assert [s for s in signals(history) if s[0] == "drift"] == []


def test_drift_needs_articles_within_the_lag() -> None:
    xs = [*wobble(10), 10.0]
    counts = [10] * 8 + [0, 0, 2]
    history = [period(i, count=c, x=x) for i, (c, x) in enumerate(zip(counts, xs, strict=True))]
    assert [s for s in signals(history) if s[0] == "drift"] == []
    counts[-1] = 3
    history = [period(i, count=c, x=x) for i, (c, x) in enumerate(zip(counts, xs, strict=True))]
    assert ("drift", 10, 10) in signals(history)


def test_drift_is_skipped_when_the_lag_period_is_missing() -> None:
    xs = wobble(12)
    history = [period(i, x=x) for i, x in enumerate(xs) if i != 7]
    history.append(period(12, x=xs[-1] + 5.0))
    # Period 10 compares with the missing period 7; period 12 with period 9 still fires.
    assert [s for s in signals(history) if s[0] == "drift"] == [("drift", 12, 12)]


def test_drift_keywords_compare_with_the_lag_period() -> None:
    xs = [*wobble(10), 20.0]
    history = [period(i, x=x) for i, x in enumerate(xs)]
    history[-1] = period(10, x=20.0, keywords=[("rocket", 0.6), ("bread", 0.2)])
    (drift,) = [s for s in detect_topic(7, history, EPSILON, CONFIG) if s.signal_type == "drift"]
    assert [(k.term, k.change) for k in drift.keywords] == [
        ("rocket", "entered"),
        ("oven", "left"),
        ("bread", "fell"),
    ]


# Attribution


def test_keyword_changes_rank_each_kind_and_keep_ranks() -> None:
    before = [("a", 0.9), ("b", 0.5), ("c", 0.4), ("d", 0.1)]
    after = [("b", 0.8), ("e", 0.7), ("a", 0.6), ("d", 0.1), ("f", 0.05)]
    changes = keyword_changes(before, after, top_n=5)
    assert changes == [
        KeywordChange("e", "entered", None, 0.7, None, 2),
        KeywordChange("f", "entered", None, 0.05, None, 5),
        KeywordChange("c", "left", 0.4, None, 3, None),
        KeywordChange("b", "rose", 0.5, 0.8, 2, 1),
        KeywordChange("a", "fell", 0.9, 0.6, 1, 3),
    ]
    # An unchanged term is in no category; top_n applies per kind.
    assert [c.term for c in keyword_changes(before, after, top_n=1)] == ["e", "c", "b", "a"]


def test_keyword_ties_go_by_term() -> None:
    changes = keyword_changes([], [("zeta", 0.5), ("alpha", 0.5)], top_n=5)
    assert [c.term for c in changes] == ["alpha", "zeta"]


CANDIDATES = [
    (30, np.array([3.0, 0.0])),
    (20, np.array([0.0, 1.0])),
    (10, np.array([1.0, 0.0])),
    (40, np.array([0.0, 2.0])),
]


def test_articles_are_ranked_by_distance_with_ties_by_id() -> None:
    centroid = np.zeros(2)
    expected = [RankedArticle(10, 1.0, None), RankedArticle(20, 1.0, None)]
    assert rank_articles(CANDIDATES, centroid, top_n=2) == expected
    assert rank_articles(list(reversed(CANDIDATES)), centroid, top_n=2) == expected
    assert rank_articles([], centroid, top_n=3) == []


def test_drift_articles_are_ranked_by_how_far_they_pulled_the_centroid() -> None:
    # The centroid moved from (0, 0) to (1, 0): article 30 lies furthest in that direction,
    # although article 10 lies nearest the new centroid.
    ranked = rank_articles(CANDIDATES, np.array([1.0, 0.0]), top_n=2, origin=np.zeros(2))
    assert [a.article_id for a in ranked] == [30, 10]
    assert ranked[0].displacement == pytest.approx(3.0)
    assert ranked[0].distance == pytest.approx(2.0)
    assert ranked[1].displacement == pytest.approx(1.0)
