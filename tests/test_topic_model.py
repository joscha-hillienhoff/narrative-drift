import numpy as np
import pytest

from narrative_drift.topics.model import (
    PeriodBatch,
    PeriodResult,
    TopicModelConfig,
    cold_start,
    process_period,
)
from narrative_drift.topics.store import deserialize, serialize

# Three invented themes, each a direction in an 8-dimensional embedding space.
THEMES = {
    "bakery": (0, "bread oven orbit bakery flour"),
    "umbrella": (1, "umbrella rain forecast weather cloud"),
    "garden": (2, "robot garden soil seed harvest"),
}
CONFIG = TopicModelConfig(
    warmup_articles=40, pca_components=3, epsilon_percentile=5.0, fading_lambda=0.02
)


def batch(spec: list[tuple[str, int]], seed: int) -> PeriodBatch:
    """`spec` lists (theme, article count); every article also mentions two shared words."""
    rng = np.random.default_rng(seed)
    ids, embeddings, texts = [], [], []
    for theme, count in spec:
        axis, words = THEMES[theme]
        for _ in range(count):
            ids.append(seed * 1000 + len(ids))
            embeddings.append(np.eye(8)[axis] * 3 + rng.normal(0, 0.05, 8))
            texts.append(" ".join(rng.choice(words.split(), 4)) + " news market")
    return PeriodBatch(ids, np.array(embeddings), texts)


WARMUP = batch([("bakery", 20), ("umbrella", 20)], seed=1)
LATER = [
    batch([("bakery", 20), ("umbrella", 20), ("garden", 20)], seed=2),
    batch([("garden", 30)], seed=3),
    batch([("garden", 30)], seed=4),
    batch([("garden", 30)], seed=5),
    batch([("garden", 60)], seed=6),
]


def theme_of(topic_keywords: list[tuple[str, float]]) -> str:
    terms = {term for term, _ in topic_keywords}
    return max(THEMES, key=lambda theme: len(terms & set(THEMES[theme][1].split())))


def run(periods: list[PeriodBatch]) -> list[PeriodResult]:
    state = cold_start(CONFIG, WARMUP)
    return [process_period(state, CONFIG, b) for b in periods]


def test_cold_start_fits_pca_epsilon_and_vocabulary() -> None:
    state = cold_start(CONFIG, WARMUP)
    assert state.pca.n_components_ == 3
    assert 0 < state.denstream.epsilon < 1
    assert "bread" in state.vocabulary.index
    assert "garden" not in state.vocabulary.index


def test_cold_start_needs_more_articles_than_components() -> None:
    with pytest.raises(ValueError, match="at least 4"):
        cold_start(CONFIG, batch([("bakery", 3)], seed=1))


def test_topics_are_born_with_their_theme_keywords() -> None:
    first, second, *_ = run([WARMUP, *LATER])
    assert {theme_of(t.keywords) for t in first.topics} == {"bakery", "umbrella"}
    assert {theme_of(t.keywords) for t in second.topics} == {"bakery", "umbrella", "garden"}
    # Words in every article of every topic never make it to the top keywords.
    assert all(t.keywords[0][0] not in {"news", "market"} for t in second.topics)
    # The garden words were outside the warm-up vocabulary and joined it.
    garden = [t for t in second.topics if theme_of(t.keywords) == "garden"]
    assert garden and all(t.article_count > 0 for t in garden)


def test_assignments_cover_every_article_and_match_topic_counts() -> None:
    (result,) = run([WARMUP])
    assert [a.article_id for a in result.assignments] == WARMUP.article_ids
    assigned = sum(a.topic_id is not None for a in result.assignments)
    assert assigned == sum(t.article_count for t in result.topics)
    assert all(a.distance is not None for a in result.assignments)


def test_macro_clusters_never_mix_themes() -> None:
    results = run([WARMUP, *LATER])
    themes_by_macro: dict[int | None, set[str]] = {}
    for topic in results[1].topics:
        themes_by_macro.setdefault(topic.macro_id, set()).add(theme_of(topic.keywords))
    assert None not in themes_by_macro
    assert all(len(themes) == 1 for themes in themes_by_macro.values())
    assert len(themes_by_macro) >= 3


def test_topics_without_new_articles_retire_once_and_disappear() -> None:
    results = run([WARMUP, *LATER])
    retired = [(i, t) for i, r in enumerate(results) for t in r.topics if t.status == "retired"]
    assert retired, "the bakery and umbrella topics stop receiving articles and fade out"
    for index, topic in retired:
        assert topic.article_count == 0
        assert topic.macro_id is None
        assert theme_of(topic.keywords) in {"bakery", "umbrella"}
        later_ids = {t.topic_id for r in results[index + 1 :] for t in r.topics}
        assert topic.topic_id not in later_ids
    last = results[-1].topics
    assert {theme_of(t.keywords) for t in last if t.status == "active"} == {"garden"}


def test_a_restored_checkpoint_continues_exactly_like_an_uninterrupted_run() -> None:
    uninterrupted = run([WARMUP, *LATER])

    state = cold_start(CONFIG, WARMUP)
    resumed = [process_period(state, CONFIG, WARMUP), process_period(state, CONFIG, LATER[0])]
    state = deserialize(serialize(state))
    resumed += [process_period(state, CONFIG, b) for b in LATER[1:]]

    assert resumed == uninterrupted
