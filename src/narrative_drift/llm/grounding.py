"""Grounding check: do the terms a model cites really occur in the articles it was shown?

The terms are c-TF-IDF keywords, often joined phrases such as `elon_musk`, which rarely appear
verbatim in prose. Each article's `keyword_text` holds its tokens in exactly that form, so a
term occurs in an article when it is one of the article's keyword tokens. Nothing here trusts
the model: the claims come from its reply, the evidence from the database.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Grounding:
    coverage: float | None
    """Share of the terms the model cites that occur in the keywords of at least one attributed
    article; None when it cites no term."""
    disagreements: int
    """(term, article) pairs on which the model's claim and the keywords disagree."""
    low: bool
    """Coverage is below the threshold."""
    terms: list[dict[str, Any]]
    """Per term: the articles the model cites it for and the articles whose keywords hold it."""


def occurrences(terms: Sequence[str], article_keywords: Mapping[int, str]) -> set[tuple[str, int]]:
    """(term, article) pairs where the term is one of the article's keyword tokens."""
    lowered = {term.lower(): term for term in terms}
    found = set()
    for article_id, keyword_text in article_keywords.items():
        tokens = set(keyword_text.lower().split())
        found.update((term, article_id) for low, term in lowered.items() if low in tokens)
    return found


def assess(
    terms: Sequence[str],
    claims: set[tuple[str, int]],
    article_keywords: Mapping[int, str],
    threshold: float,
) -> Grounding:
    """Compare the model's (term, article) claims with the articles' keyword tokens.

    A disagreement is counted over every term crossed with every article the model was shown:
    a pair neither side names is agreement, a pair only one side names is not.
    """
    verified = occurrences(terms, article_keywords)
    cited = {term for term, _ in claims}
    grounded = cited & {term for term, _ in verified}
    coverage = len(grounded) / len(cited) if cited else None
    disagreements = sum(
        ((term, article_id) in claims) != ((term, article_id) in verified)
        for term in terms
        for article_id in article_keywords
    )
    details = [
        {
            "term": term,
            "cited_in": sorted(a for t, a in claims if t == term),
            "found_in": sorted(a for t, a in verified if t == term),
        }
        for term in terms
    ]
    return Grounding(
        coverage=coverage,
        disagreements=disagreements,
        low=coverage is not None and coverage < threshold,
        terms=details,
    )
