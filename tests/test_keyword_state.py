from collections import Counter

import numpy as np
import pytest
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer

from narrative_drift.topics.keyword_state import (
    Vocabulary,
    dedupe_compound_terms,
    keyword_centroid,
    pad_columns,
    rank_keywords,
    stable_keywords,
    streaming_ctfidf,
)

BAKERY = [
    "bread oven orbit market",
    "bread flour orbit market",
    "oven flour bread market",
]
UMBRELLA = [
    "umbrella rain forecast market",
    "rain cloud umbrella market",
    "forecast cloud rain market",
]


def test_vocabulary_transform_matches_a_sublinear_tfidf_vectorizer() -> None:
    corpus = [*BAKERY, *UMBRELLA, "bread bread bread rain"]
    vocabulary = Vocabulary(corpus, min_df=2, max_df=1.0)
    reference = TfidfVectorizer(min_df=2, sublinear_tf=True, stop_words="english").fit(corpus)
    assert vocabulary.terms == list(reference.get_feature_names_out())
    expected = reference.transform(corpus).toarray()
    assert vocabulary.transform(corpus).toarray() == pytest.approx(expected)


def test_vocabulary_drops_stop_words_and_ai() -> None:
    vocabulary = Vocabulary(["the ai bread", "the ai bread"], min_df=1, max_df=1.0)
    assert vocabulary.terms == ["bread"]


def test_expansion_appends_terms_and_keeps_existing_indices() -> None:
    vocabulary = Vocabulary(BAKERY, min_df=1, max_df=1.0)
    before = dict(vocabulary.index)
    idf_before = vocabulary.idf.copy()
    assert vocabulary.expand({"bread": 3, "yeast": 1}, n_documents=4) == ["yeast"]
    assert {t: vocabulary.index[t] for t in before} == before
    assert vocabulary.index["yeast"] == len(before)
    assert vocabulary.idf[: len(before)] == pytest.approx(idf_before)
    assert vocabulary.idf[-1] == pytest.approx(np.log(5 / 2) + 1)
    assert vocabulary.transform(["yeast"]).toarray()[0, -1] == pytest.approx(1.0)


def test_expansion_order_does_not_depend_on_the_order_of_the_counts() -> None:
    orders = []
    for counts in ({"yeast": 2, "crust": 2, "dough": 2}, {"dough": 2, "yeast": 2, "crust": 2}):
        vocabulary = Vocabulary(BAKERY, min_df=1, max_df=1.0)
        assert vocabulary.expand(counts, n_documents=4) == ["crust", "dough", "yeast"]
        orders.append(vocabulary.terms)
    assert orders[0] == orders[1]


def test_pad_columns() -> None:
    vectors = {1: sparse.csr_matrix([[1.0, 2.0]])}
    pad_columns(vectors, 4)
    assert vectors[1].toarray().tolist() == [[1.0, 2.0, 0.0, 0.0]]


def test_keyword_centroid_divides_by_weight() -> None:
    cf1 = sparse.csr_matrix([[2.0, 4.0]])
    assert keyword_centroid(cf1, 2.0).tolist() == [1.0, 2.0]
    assert keyword_centroid(cf1, 0.0) is None


def test_ctfidf_ranks_topic_specific_terms_above_shared_ones() -> None:
    vocabulary = Vocabulary([*BAKERY, *UMBRELLA], min_df=1, max_df=1.0)
    cf1 = {
        0: sparse.csr_matrix(vocabulary.transform(BAKERY).sum(axis=0)),
        1: sparse.csr_matrix(vocabulary.transform(UMBRELLA).sum(axis=0)),
    }
    scores = streaming_ctfidf(cf1, {0: 3.0, 1: 3.0}, [0, 1])
    doc_freq = {0: Counter(), 1: Counter()}
    for topic_id, texts in [(0, BAKERY), (1, UMBRELLA)]:
        for text in texts:
            doc_freq[topic_id].update(vocabulary.tokens(text))

    ranked = {
        topic_id: rank_keywords(scores[topic_id], vocabulary.terms, doc_freq[topic_id], 2, 9)
        for topic_id in (0, 1)
    }
    # "bread" is in every bakery article; "market" is in every article of both topics and sinks
    # below terms in only two of them. The other topic's terms score zero and are left out.
    assert ranked[0] == ["bread", "flour", "orbit", "oven", "market"]
    assert ranked[1] == ["rain", "cloud", "forecast", "umbrella", "market"]


def test_rank_keywords_applies_the_document_frequency_floor() -> None:
    terms = ["once", "often"]
    scores = np.array([0.9, 0.5])
    assert rank_keywords(scores, terms, Counter({"once": 1, "often": 3}), 2, 2) == ["often"]
    # A young topic where no term reaches the floor falls back to plain scores.
    assert rank_keywords(scores, terms, Counter({"once": 1, "often": 1}), 2, 2) == terms


def test_dedupe_keeps_the_higher_ranked_of_overlapping_terms() -> None:
    ranked = ["electric_vehicle", "vehicle", "battery", "electric", "charging_battery", "grid"]
    assert dedupe_compound_terms(ranked, 3) == ["electric_vehicle", "battery", "grid"]


def test_hysteresis_keeps_displayed_terms_within_the_buffer() -> None:
    ranked = ["new1", "new2", "old", "x", "y"]
    assert stable_keywords({"old"}, ranked, top_n=2, buffer=1) == {"old", "new1"}
    # Without enough buffer, "old" drops out.
    assert stable_keywords({"old"}, ranked, top_n=2, buffer=0) == {"new1", "new2"}
