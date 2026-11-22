"""Streaming c-TF-IDF keyword state of the topics.

Each topic keeps a faded sum of its articles' TF-IDF vectors (a keyword CF1, the vocabulary
counterpart of DenStream's CF1) and its faded weight; their ratio is the topic's keyword
centroid. c-TF-IDF reweights the centroids by how many active topics use a term at all, so
terms shared by every topic sink. A hysteresis buffer keeps the displayed keyword list from
flickering between periods.

The vocabulary is fitted on the warm-up articles and then only grows: terms outside it that
reach a minimum document frequency are appended at new indices, and every keyword CF1 is padded
with zero columns, so existing indices and IDF values never change.
"""

from collections import Counter
from collections.abc import Iterable, Sequence

import numpy as np
from scipy import sparse
from scipy.sparse import linalg as sparse_linalg
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

# Ranks highly for nearly every topic of a tech-news corpus without describing any of them.
EXTRA_STOP_WORDS = frozenset({"ai"})


class Vocabulary:
    """Term index with IDF values; transforms texts like a sublinear-TF, L2-normed TF-IDF."""

    def __init__(self, texts: Sequence[str], min_df: int = 2, max_df: float = 0.95) -> None:
        vectorizer = TfidfVectorizer(
            stop_words=sorted(ENGLISH_STOP_WORDS | EXTRA_STOP_WORDS),
            min_df=min_df,
            max_df=max_df,
            sublinear_tf=True,
        )
        vectorizer.fit(texts)
        self.analyzer = vectorizer.build_analyzer()
        self.terms: list[str] = list(vectorizer.get_feature_names_out())
        self.index: dict[str, int] = {term: i for i, term in enumerate(self.terms)}
        self.idf: np.ndarray = vectorizer.idf_.copy()

    def __len__(self) -> int:
        return len(self.terms)

    def tokens(self, text: str) -> set[str]:
        return set(self.analyzer(text))

    def transform(self, texts: Sequence[str]) -> sparse.csr_matrix:
        rows, cols, values = [], [], []
        for row, text in enumerate(texts):
            counts = Counter(t for t in self.analyzer(text) if t in self.index)
            for term, count in counts.items():
                rows.append(row)
                cols.append(self.index[term])
                values.append((1.0 + np.log(count)) * self.idf[self.index[term]])
        matrix = sparse.csr_matrix(
            (values, (rows, cols)), shape=(len(texts), len(self)), dtype=np.float64
        )
        norms = sparse_linalg.norm(matrix, axis=1)
        norms[norms == 0] = 1.0
        return sparse.csr_matrix(matrix.multiply(1.0 / norms[:, None]))

    def expand(self, document_frequencies: dict[str, int], n_documents: int) -> list[str]:
        """Append unknown terms with the smoothed IDF of their document frequency so far.

        Terms are appended in sorted order: the caller's counts are collected from sets, whose
        order differs between processes, and a term's index breaks ties in the keyword ranking.
        """
        added = sorted(term for term in document_frequencies if term not in self.index)
        for term in added:
            self.index[term] = len(self.terms)
            self.terms.append(term)
        if added:
            new_idf = [np.log((1 + n_documents) / (1 + document_frequencies[t])) + 1 for t in added]
            self.idf = np.append(self.idf, new_idf)
        return added


def fading_factor(delta_t: float, lambd: float) -> float:
    """DenStream's fading function, reused for the keyword CF1 vectors."""
    return 2 ** (-lambd * delta_t)


def pad_columns(vectors: dict[int, sparse.csr_matrix], n_columns: int) -> None:
    """Zero-pad every vector in place to `n_columns` columns after a vocabulary expansion."""
    for topic_id, vector in vectors.items():
        missing = n_columns - vector.shape[1]
        if missing > 0:
            pad = sparse.csr_matrix((vector.shape[0], missing), dtype=vector.dtype)
            vectors[topic_id] = sparse.hstack([vector, pad], format="csr")


def keyword_centroid(cf1: sparse.csr_matrix, weight: float) -> np.ndarray | None:
    """CF1 divided by weight, as DenStream's centre; None for a topic without weight."""
    if weight <= 0:
        return None
    return np.asarray(cf1.todense()).ravel() / weight


def streaming_ctfidf(
    cf1: dict[int, sparse.csr_matrix], weights: dict[int, float], topic_ids: Iterable[int]
) -> dict[int, np.ndarray]:
    """c-TF-IDF scores per topic, penalising terms by the number of topics they occur in."""
    centroids = {}
    for topic_id in topic_ids:
        centroid = keyword_centroid(cf1[topic_id], weights[topic_id])
        if centroid is not None:
            centroids[topic_id] = centroid
    if not centroids:
        return {}
    topic_frequency = sum((c > 0).astype(float) for c in centroids.values())
    idf = np.log(1 + len(centroids) / (topic_frequency + 1e-6))
    return {topic_id: centroid * idf for topic_id, centroid in centroids.items()}


def rank_keywords(
    scores: np.ndarray,
    terms: Sequence[str],
    term_doc_freq: Counter,
    min_term_doc_freq: int,
    top_n: int,
) -> list[str]:
    """Top terms by c-TF-IDF among those in at least `min_term_doc_freq` of the topic's articles.

    The document-frequency floor keeps a name mentioned in a single article off the list. A young
    topic where no term reaches the floor yet falls back to the unfiltered scores.
    """
    eligible = np.array([term_doc_freq.get(term, 0) >= min_term_doc_freq for term in terms])
    filtered = np.where(eligible, scores, 0.0)
    if filtered.sum() == 0:
        filtered = scores
    order = np.argsort(-filtered, kind="stable")
    return [terms[i] for i in order[:top_n] if filtered[i] > 0]


def dedupe_compound_terms(ranked: Sequence[str], top_n: int) -> list[str]:
    """Drop a term whose words are a subset or superset of a higher-ranked term's words.

    Merged entities are joined with underscores, so `electric_vehicle` and `vehicle` overlap and
    only the higher-ranked of the two is kept.
    """
    accepted: list[str] = []
    word_sets: list[set[str]] = []
    for term in ranked:
        words = set(term.split("_"))
        if any(words <= other or other <= words for other in word_sets):
            continue
        accepted.append(term)
        word_sets.append(words)
        if len(accepted) == top_n:
            break
    return accepted


def stable_keywords(
    displayed: set[str], ranked: Sequence[str], top_n: int, buffer: int
) -> set[str]:
    """Hysteresis: a displayed term stays while it ranks within `top_n + buffer`."""
    retained = displayed & set(ranked[: top_n + buffer])
    newcomers = [term for term in ranked if term not in retained][: top_n - len(retained)]
    return retained | set(newcomers)
