"""Matching articles to a user topic: keyword hits define a seed, embeddings widen it.

A user topic is a name and a few keywords. Its keyword articles are the run's articles whose
title or text contains one of the keywords, as a whole word or phrase, ignoring case, and its
seed is their mean embedding. The topic matches every keyword article and, beyond them, every
article of the run whose embedding is as close to the seed as most keyword articles are: the
threshold is a quantile of the keyword articles' own distances to the seed. So coverage of the
same subject under other words comes in, while the topic can still move away from its seed
when the keyword articles do. Everything here is pure; the distances are computed in the
database.
"""

import re
from collections.abc import Iterable, Sequence

import numpy as np


def normalize_keywords(keywords: Iterable[str]) -> list[str]:
    """Keywords with their whitespace collapsed, without empty ones and without repeats that
    differ only in case, in their first order."""
    seen: set[str] = set()
    normalized = []
    for keyword in keywords:
        cleaned = " ".join(keyword.split())
        if cleaned and cleaned.casefold() not in seen:
            seen.add(cleaned.casefold())
            normalized.append(cleaned)
    return normalized


def keyword_pattern(keywords: Sequence[str]) -> str:
    """A PostgreSQL regular expression, for the case-insensitive `~*`, that matches any keyword
    as a whole word or phrase; the words of a phrase may be separated by any whitespace."""
    if not keywords:
        raise ValueError("a user topic needs at least one keyword")
    phrases = (r"\s+".join(re.escape(word) for word in keyword.split()) for keyword in keywords)
    return r"\m(?:" + "|".join(phrases) + r")\M"


def seed(embeddings: np.ndarray) -> np.ndarray:
    """The seed of a user topic: the mean of its keyword articles' embeddings."""
    return np.asarray(embeddings, dtype=np.float64).mean(axis=0)


def threshold(keyword_distances: Sequence[float], quantile: float) -> float:
    """The match threshold: the `quantile` of the keyword articles' distances to the seed."""
    return float(np.quantile(np.asarray(keyword_distances, dtype=np.float64), quantile))
