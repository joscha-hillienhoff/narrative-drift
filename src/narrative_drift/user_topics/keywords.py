"""Keyword ranking of a user topic from its matched articles in a window of periods.

A user topic has no streaming keyword state: its keywords are fitted afresh for every period on
the keyword text of the articles matched in that period's window. The TF-IDF vectors of those
articles are summed into one keyword CF1, as the topic model does for its topics, and scored
with the same c-TF-IDF; with a single topic that is the mean TF-IDF vector of its articles.
There is no hysteresis, since nothing carries over from one fit to the next.
"""

from collections.abc import Sequence

import numpy as np
from scipy import sparse

from narrative_drift.topics.keyword_state import Vocabulary, streaming_ctfidf


def rank_keywords(texts: Sequence[str], top_n: int) -> list[tuple[str, float]]:
    """The `top_n` keywords of the given keyword texts with their weight, best first.

    Ties go by term. Texts without any term outside the stop words give no keywords.
    """
    texts = [text for text in texts if text]
    if not texts:
        return []
    try:
        vocabulary = Vocabulary(texts, min_df=1, max_df=1.0)
    except ValueError:  # no term left after the stop words
        return []
    cf1 = sparse.csr_matrix(vocabulary.transform(texts).sum(axis=0))
    scores = streaming_ctfidf({0: cf1}, {0: float(len(texts))}, [0])[0]
    order = np.argsort(-scores, kind="stable")
    return [(vocabulary.terms[i], float(scores[i])) for i in order[:top_n] if scores[i] > 0]
