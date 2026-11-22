"""The streaming topic model: DenStream on PCA-reduced embeddings plus c-TF-IDF keyword state.

A run starts cold on its first periods (the warm-up): they fit the PCA projection, derive
DenStream's radius `epsilon` from the distribution of pairwise distances, and fit the keyword
vocabulary. Then every period, warm-up periods included, goes through `process_period`, which
updates the clusters and keywords and returns that period's topic snapshots and article
assignments. The whole `TopicModelState` is what a checkpoint stores.
"""

import dataclasses
from collections import Counter
from dataclasses import dataclass, field

import numpy as np
from scipy import sparse
from scipy.spatial.distance import pdist
from sklearn.decomposition import PCA

from narrative_drift.topics.denstream import DenStream
from narrative_drift.topics.keyword_state import (
    Vocabulary,
    dedupe_compound_terms,
    fading_factor,
    pad_columns,
    rank_keywords,
    stable_keywords,
    streaming_ctfidf,
)


@dataclass(frozen=True)
class TopicModelConfig:
    """Parameters of a run. They shape the accumulated state, so a run keeps them for life."""

    warmup_articles: int = 2000
    """A new run warms up on its first periods until they hold at least this many articles."""
    pca_components: int = 20
    epsilon_percentile: float = 0.75
    """DenStream radius: this percentile of pairwise distances among warm-up articles."""
    epsilon_sample_size: int = 2000
    beta: float = 0.5
    mu: float = 5.0
    fading_lambda: float = 0.002
    """Fading per article: a cluster's weight halves after 1 / fading_lambda further articles."""
    outlier_factor: float = 1.0
    """An article farther than epsilon * outlier_factor from every topic is an outlier."""
    vocabulary_min_df: int = 2
    vocabulary_max_df: float = 0.95
    oov_min_df: int = 2
    """A term outside the vocabulary joins it once this many articles contained it."""
    min_term_doc_freq: int = 2
    top_n_keywords: int = 15
    keyword_pool_size: int = 45
    keyword_hysteresis: int = 5
    seed: int = 42

    def to_dict(self) -> dict[str, float | int]:
        return dataclasses.asdict(self)


@dataclass(frozen=True)
class PeriodBatch:
    """The articles of one period, in publication order."""

    article_ids: list[int]
    embeddings: np.ndarray
    keyword_texts: list[str]

    def __len__(self) -> int:
        return len(self.article_ids)


@dataclass(frozen=True)
class TopicSnapshot:
    topic_id: int
    article_count: int
    """Articles assigned to the topic in this period."""
    centroid: list[float]
    """DenStream centre in the run's PCA space."""
    keywords: list[tuple[str, float]]
    """Displayed keywords with their c-TF-IDF weight, best first."""
    status: str
    """`active`, or `retired` in the period DenStream retired the topic."""
    macro_id: int | None
    """Macro cluster of the topic in this period; None once retired."""


@dataclass(frozen=True)
class Assignment:
    article_id: int
    topic_id: int | None
    """None for an outlier."""
    distance: float | None
    """Distance to the nearest topic centre; None while no topic exists."""


@dataclass(frozen=True)
class PeriodResult:
    topics: list[TopicSnapshot]
    assignments: list[Assignment]


@dataclass
class TopicModelState:
    """Everything needed to continue a run, pickled into its checkpoints."""

    pca: PCA
    vocabulary: Vocabulary
    denstream: DenStream
    keyword_cf1: dict[int, sparse.csr_matrix] = field(default_factory=dict)
    keyword_weight: dict[int, float] = field(default_factory=dict)
    keyword_updated_at: dict[int, int] = field(default_factory=dict)
    term_doc_freq: dict[int, Counter] = field(default_factory=dict)
    displayed_keywords: dict[int, set[str]] = field(default_factory=dict)
    oov_doc_freq: Counter = field(default_factory=Counter)
    n_documents: int = 0

    def reduce(self, embeddings: np.ndarray) -> np.ndarray:
        return self.pca.transform(np.asarray(embeddings, dtype=np.float64))


def cold_start(config: TopicModelConfig, warmup: PeriodBatch) -> TopicModelState:
    """Fit PCA, epsilon and the vocabulary on the warm-up articles."""
    if len(warmup) <= config.pca_components:
        raise ValueError(
            f"the warm-up has {len(warmup)} articles; at least {config.pca_components + 1} are "
            "needed to fit the PCA projection"
        )
    embeddings = np.asarray(warmup.embeddings, dtype=np.float64)
    pca = PCA(n_components=config.pca_components, svd_solver="full").fit(embeddings)
    reduced = pca.transform(embeddings)

    rng = np.random.default_rng(config.seed)
    sample_size = min(config.epsilon_sample_size, len(reduced))
    sample = rng.choice(len(reduced), size=sample_size, replace=False)
    epsilon = float(np.percentile(pdist(reduced[sample]), config.epsilon_percentile))
    if epsilon <= 0:
        raise ValueError("the warm-up articles are too similar to derive a cluster radius")

    return TopicModelState(
        pca=pca,
        vocabulary=Vocabulary(
            warmup.keyword_texts, config.vocabulary_min_df, config.vocabulary_max_df
        ),
        denstream=DenStream(
            epsilon=epsilon,
            beta=config.beta,
            mu=config.mu,
            lambd=config.fading_lambda,
            outlier_factor=config.outlier_factor,
        ),
    )


def process_period(
    state: TopicModelState, config: TopicModelConfig, batch: PeriodBatch
) -> PeriodResult:
    """Feed one period's articles through the model, updating `state` in place."""
    reduced = state.reduce(batch.embeddings)
    retired = state.denstream.learn(reduced)
    labels, distances = state.denstream.assign(reduced)
    current_time = state.denstream.time - 1

    _fade_keyword_state(state, config, current_time)
    _expand_vocabulary(state, config, batch.keyword_texts)
    _merge_articles(state, labels, batch.keyword_texts, current_time)
    scores, keywords = _rank_topic_keywords(state, config)

    counts = Counter(int(label) for label in labels if label != -1)
    centers = state.denstream.centers() | retired
    macro = state.denstream.macro_clusters()
    index = state.vocabulary.index
    topics = [
        TopicSnapshot(
            topic_id=topic_id,
            article_count=counts.get(topic_id, 0),
            centroid=centers[topic_id].tolist(),
            keywords=[(term, float(scores[topic_id][index[term]])) for term in keywords[topic_id]],
            status="retired" if topic_id in retired else "active",
            macro_id=macro.get(topic_id),
        )
        for topic_id in state.keyword_cf1
    ]
    # Retired topics got their last snapshot above; from now on they are no longer tracked.
    _evict(state, retired)

    assignments = [
        Assignment(
            article_id=article_id,
            topic_id=None if label == -1 else int(label),
            distance=None if np.isnan(distance) else float(distance),
        )
        for article_id, label, distance in zip(batch.article_ids, labels, distances, strict=True)
    ]
    return PeriodResult(topics=topics, assignments=assignments)


def _fade_keyword_state(state: TopicModelState, config: TopicModelConfig, now: int) -> None:
    for topic_id, updated_at in state.keyword_updated_at.items():
        if now > updated_at:
            factor = fading_factor(now - updated_at, config.fading_lambda)
            state.keyword_cf1[topic_id] = state.keyword_cf1[topic_id] * factor
            state.keyword_weight[topic_id] *= factor
        state.keyword_updated_at[topic_id] = now


def _expand_vocabulary(state: TopicModelState, config: TopicModelConfig, texts: list[str]) -> None:
    vocabulary = state.vocabulary
    for text in texts:
        state.n_documents += 1
        state.oov_doc_freq.update(t for t in vocabulary.tokens(text) if t not in vocabulary.index)
    promotable = {t: df for t, df in state.oov_doc_freq.items() if df >= config.oov_min_df}
    added = vocabulary.expand(promotable, state.n_documents)
    if added:
        pad_columns(state.keyword_cf1, len(vocabulary))
        for term in added:
            del state.oov_doc_freq[term]


def _merge_articles(state: TopicModelState, labels: np.ndarray, texts: list[str], now: int) -> None:
    members: dict[int, list[str]] = {}
    for label, text in zip(labels, texts, strict=True):
        if label != -1:
            members.setdefault(int(label), []).append(text)
    for topic_id, topic_texts in members.items():
        if topic_id not in state.keyword_cf1:
            state.keyword_cf1[topic_id] = sparse.csr_matrix((1, len(state.vocabulary)))
            state.keyword_weight[topic_id] = 0.0
            state.keyword_updated_at[topic_id] = now
            state.term_doc_freq[topic_id] = Counter()
        vectors = state.vocabulary.transform(topic_texts)
        state.keyword_cf1[topic_id] = state.keyword_cf1[topic_id] + sparse.csr_matrix(
            vectors.sum(axis=0)
        )
        state.keyword_weight[topic_id] += len(topic_texts)
        for text in topic_texts:
            state.term_doc_freq[topic_id].update(state.vocabulary.tokens(text))


def _rank_topic_keywords(
    state: TopicModelState, config: TopicModelConfig
) -> tuple[dict[int, np.ndarray], dict[int, list[str]]]:
    """c-TF-IDF scores and the hysteresis-smoothed keyword list of every tracked topic."""
    scores = streaming_ctfidf(state.keyword_cf1, state.keyword_weight, state.keyword_cf1)
    keywords: dict[int, list[str]] = {}
    for topic_id in state.keyword_cf1:
        topic_scores = scores.get(topic_id)
        if topic_scores is None:
            keywords[topic_id] = []
            continue
        pool = dedupe_compound_terms(
            rank_keywords(
                topic_scores,
                state.vocabulary.terms,
                state.term_doc_freq[topic_id],
                config.min_term_doc_freq,
                config.keyword_pool_size,
            ),
            config.keyword_pool_size,
        )
        displayed = stable_keywords(
            state.displayed_keywords.get(topic_id, set()),
            pool,
            config.top_n_keywords,
            config.keyword_hysteresis,
        )
        state.displayed_keywords[topic_id] = displayed
        # Ordered by the current ranking, not by set order.
        keywords[topic_id] = [term for term in pool if term in displayed][: config.top_n_keywords]
    return scores, keywords


def _evict(state: TopicModelState, retired: dict[int, np.ndarray]) -> None:
    for topic_id in retired:
        for table in (
            state.keyword_cf1,
            state.keyword_weight,
            state.keyword_updated_at,
            state.term_doc_freq,
            state.displayed_keywords,
        ):
            table.pop(topic_id, None)
