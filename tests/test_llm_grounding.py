import pytest

from narrative_drift.llm.grounding import assess, occurrences

ARTICLE_KEYWORDS = {
    101: "rocket launch elon_musk orbit",
    102: "bread oven Rocket",
}


def test_terms_match_whole_keyword_tokens_only() -> None:
    found = occurrences(["rocket", "elon", "elon_musk", "bread", "crust"], ARTICLE_KEYWORDS)
    assert found == {("rocket", 101), ("rocket", 102), ("elon_musk", 101), ("bread", 102)}


def test_coverage_is_the_share_of_cited_terms_found_in_the_articles() -> None:
    terms = ["rocket", "bread", "crust", "orbit"]
    claims = {("rocket", 101), ("bread", 101), ("crust", 102)}
    grounding = assess(terms, claims, ARTICLE_KEYWORDS, threshold=0.8)
    # rocket and bread occur in the articles (bread only in 102), crust in none.
    assert grounding.coverage == pytest.approx(2 / 3)
    assert grounding.low
    # Wrong: bread in 101, crust in 102. Missed: rocket in 102, bread in 102, orbit in 101.
    assert grounding.disagreements == 5
    by_term = {t["term"]: t for t in grounding.terms}
    assert by_term["bread"] == {"term": "bread", "cited_in": [101], "found_in": [102]}
    assert by_term["orbit"] == {"term": "orbit", "cited_in": [], "found_in": [101]}


def test_exact_claims_are_fully_grounded() -> None:
    terms = ["rocket", "bread"]
    claims = occurrences(terms, ARTICLE_KEYWORDS)
    grounding = assess(terms, claims, ARTICLE_KEYWORDS, threshold=0.8)
    assert grounding.coverage == 1.0
    assert grounding.disagreements == 0
    assert not grounding.low


def test_no_cited_term_has_no_coverage() -> None:
    grounding = assess(["rocket"], set(), ARTICLE_KEYWORDS, threshold=0.8)
    assert grounding.coverage is None
    assert not grounding.low
    assert grounding.disagreements == 2
