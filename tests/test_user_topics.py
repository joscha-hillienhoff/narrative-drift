"""The pure parts of user topics: keywords, the match threshold, keyword ranking and states."""

import numpy as np
import pytest

from narrative_drift.user_topics.keywords import rank_keywords
from narrative_drift.user_topics.matching import (
    keyword_pattern,
    normalize_keywords,
    seed,
    threshold,
)
from narrative_drift.user_topics.states import Match, history


def test_keywords_are_trimmed_and_deduplicated_ignoring_case() -> None:
    assert normalize_keywords(["  Orbital   Crumbs ", "bread", "BREAD", "", "  ", "oven"]) == [
        "Orbital Crumbs",
        "bread",
        "oven",
    ]


def test_keyword_pattern_matches_whole_words_and_phrases_with_any_whitespace() -> None:
    assert keyword_pattern(["bread", "Orbital Crumbs"]) == r"\m(?:bread|Orbital\s+Crumbs)\M"


def test_keyword_pattern_escapes_regular_expression_characters() -> None:
    assert keyword_pattern(["C++", "a.b"]) == r"\m(?:C\+\+|a\.b)\M"


def test_keyword_pattern_needs_a_keyword() -> None:
    with pytest.raises(ValueError, match="at least one keyword"):
        keyword_pattern([])


def test_seed_is_the_mean_embedding_and_threshold_a_quantile() -> None:
    assert seed(np.array([[1.0, 0.0], [0.0, 1.0]])).tolist() == [0.5, 0.5]
    distances = [0.1, 0.2, 0.3, 0.4, 0.5]
    assert threshold(distances, 0.5) == pytest.approx(0.3)
    assert threshold(distances, 1.0) == pytest.approx(0.5)


def test_keywords_are_ranked_by_mean_tfidf_with_ties_by_term() -> None:
    # Terms used more often rank higher.
    assert [t for t, _ in rank_keywords(["bread bread oven", "bread oven"], 5)] == ["bread", "oven"]
    # Equal weights go by term.
    texts = ["oven bread", "flour crust"]
    ranked = rank_keywords(texts, top_n=10)
    assert [term for term, _ in ranked] == ["bread", "crust", "flour", "oven"]
    assert len({weight for _, weight in ranked}) == 1
    assert rank_keywords(texts, top_n=2) == ranked[:2]
    assert rank_keywords(texts, top_n=10) == ranked  # deterministic


def test_keywords_of_no_text_or_only_stop_words_are_empty() -> None:
    assert rank_keywords([], 5) == []
    assert rank_keywords(["", ""], 5) == []
    assert rank_keywords(["the and of", "it is"], 5) == []


def _match(article_id: int, index: int, x: float, text: str = "bread oven") -> Match:
    return Match(
        article_id, index, distance=x / 10, keyword_hit=True, point=np.array([x]), text=text
    )


def test_history_starts_at_the_first_match_and_counts_zero_periods() -> None:
    matches = [_match(1, 2, 1.0), _match(2, 2, 3.0), _match(3, 4, 5.0, "flour crust")]
    states = history(matches, indices=[0, 1, 2, 3, 4, 6], window=2, top_keywords=3)

    assert [s.period.index for s in states] == [2, 3, 4, 6]
    assert [s.period.article_count for s in states] == [2, 0, 1, 0]
    # The window holds the period and the one before it.
    assert [s.window_articles for s in states] == [2, 2, 1, 0]
    assert [s.period.centroid.tolist() for s in states] == [[2.0], [2.0], [5.0], [5.0]]
    assert states[0].mean_distance == pytest.approx(0.2)
    assert states[2].mean_distance == pytest.approx(0.5)
    # An empty window keeps the last centroid and keywords but has no mean distance.
    assert states[3].mean_distance is None
    assert states[3].period.keywords == states[2].period.keywords
    assert {term for term, _ in states[2].period.keywords} == {"flour", "crust"}
    assert not any(s.period.retired for s in states)


def test_history_without_matches_is_empty() -> None:
    assert history([], indices=[0, 1, 2], window=2, top_keywords=3) == []
