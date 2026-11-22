import json
from datetime import date

import pytest

from narrative_drift.llm import prompts
from narrative_drift.llm.prompts import InvalidReply, KeywordLists, PromptArticle

ARTICLES = [
    PromptArticle(1, "Invented rocket story", "rocket launch orbit"),
    PromptArticle(2, "Invented bakery story", "bread oven"),
]
KEYWORDS = KeywordLists(entered=["rocket"], left=["crust"], rose=["oven"], fell=["bread"])


def test_label_prompt_lists_keywords_and_titles() -> None:
    prompt = prompts.label_prompt(["bread", "oven"], ["Invented headline one", "Invented two"])
    assert "Keywords of the topic, most characteristic first: bread, oven" in prompt
    assert "- Invented headline one\n- Invented two" in prompt
    assert '"label"' in prompt and '"description"' in prompt


def test_parse_label() -> None:
    reply = '```json\n{"label": " Orbital bakeries ", "description": "Invented bakeries."}\n```'
    assert prompts.parse_label(reply) == prompts.Label("Orbital bakeries", "Invented bakeries.")
    for bad in (
        "not json",
        "[1, 2]",
        '{"label": "x"}',
        '{"label": "", "description": "y"}',
        json.dumps({"label": "x" * 61, "description": "y"}),
        json.dumps({"label": "x", "description": "y" * 201}),
    ):
        with pytest.raises(InvalidReply):
            prompts.parse_label(bad)


def test_only_a_complete_code_fence_is_stripped() -> None:
    assert prompts.strip_code_fence('```json\n{"a": 1}\n```') == '{"a": 1}'
    assert prompts.strip_code_fence('```json\n{"a": 1}') == '```json\n{"a": 1}'
    assert prompts.strip_code_fence(' {"a": 1} ') == '{"a": 1}'


def test_drift_prompt_shows_keyword_changes_and_ranked_articles() -> None:
    prompt = prompts.drift_prompt("Bakeries: invented.", KEYWORDS, ARTICLES)
    assert "Topic before the shift: Bakeries: invented." in prompt
    assert "Keywords that entered the topic: rocket\n" in prompt
    assert "Keywords that left the topic: crust\n" in prompt
    assert "[Article 1] Invented rocket story\nrocket launch orbit" in prompt
    assert '"content_shift"' in prompt and '"narrative_shift"' in prompt
    assert "volume_change" not in prompt


def _drift_reply(**overrides: object) -> str:
    reply = {
        "before_summary": "Bakeries.",
        "after_summary": "Rockets.",
        "article_summaries": [
            {"rank": 1, "summary": "A rocket."},
            {"rank": 9, "summary": "An article that was never shown."},
        ],
        "term_coverage": [
            {"term": "rocket", "article_ranks": [1, 9]},
            {"term": "invented_term", "article_ranks": [1]},
            {"term": "bread", "article_ranks": []},
        ],
        "classification": "content_shift",
        "justification": "Article 1 is about rockets.",
    }
    return json.dumps(reply | overrides)


def test_parse_drift_drops_ranks_and_terms_not_in_the_prompt() -> None:
    parsed = prompts.parse_drift(_drift_reply(), KEYWORDS.terms(), {1, 2})
    assert parsed.article_summaries == {1: "A rocket."}
    assert parsed.term_claims == {("rocket", 1)}
    assert parsed.classification == "content_shift"
    assert parsed.before_summary == "Bakeries." and parsed.after_summary == "Rockets."


def test_parse_drift_rejects_malformed_replies() -> None:
    for overrides in (
        {"classification": "volume_change"},
        {"classification": "other"},
        {"justification": ""},
        {"after_summary": None},
        {"term_coverage": {"rocket": [1]}},
        {"article_summaries": [{"rank": "first"}]},
    ):
        with pytest.raises(InvalidReply):
            prompts.parse_drift(_drift_reply(**overrides), KEYWORDS.terms(), {1, 2})


def test_volume_allows_a_plain_volume_change() -> None:
    prompt = prompts.volume_prompt("Bakeries.", "increase", KEYWORDS, ARTICLES)
    assert "received more coverage than usual" in prompt
    assert '"volume_change"' in prompt
    assert "less coverage" in prompts.volume_prompt("Bakeries.", "decrease", KEYWORDS, [])
    reply = json.dumps(
        {
            "baseline_summary": "Bakeries.",
            "period_summary": "More bakeries.",
            "article_summaries": [],
            "term_coverage": [],
            "classification": "volume_change",
            "justification": "Article 2 is about bread, as usual.",
        }
    )
    parsed = prompts.parse_volume(reply, KEYWORDS.terms(), {1, 2})
    assert parsed.classification == "volume_change"
    assert parsed.before_summary == "Bakeries." and parsed.after_summary == "More bakeries."


def test_birth_prompt_and_reply() -> None:
    prompt = prompts.birth_prompt(["rocket", "orbit"], ARTICLES)
    assert "Keywords of the new topic: rocket, orbit" in prompt
    assert "classification" not in prompt
    reply = json.dumps(
        {
            "summary": "A new invented rocket topic.",
            "article_summaries": [{"rank": 2, "summary": "Bread."}],
            "term_coverage": [{"term": "orbit", "article_ranks": [1]}],
        }
    )
    parsed = prompts.parse_birth(reply, ["rocket", "orbit"], {1, 2})
    assert parsed.summary == "A new invented rocket topic."
    assert parsed.term_claims == {("orbit", 1)}


def test_death_prompt_has_no_articles_and_asks_for_no_cause() -> None:
    prompt = prompts.death_prompt(
        ["bread", "oven"],
        date(2024, 1, 1),
        date(2024, 3, 4),
        [(date(2024, 2, 26), 3), (date(2024, 3, 4), 1), (date(2024, 3, 11), 0)],
    )
    assert "tracked from 2024-01-01 to 2024-03-04" in prompt
    assert "2024-02-26: 3, 2024-03-04: 1, 2024-03-11: 0" in prompt
    assert "[Article" not in prompt
    assert "Do not state or imply a cause." in prompt
    parsed = prompts.parse_death('{"summary": "It covered invented bakeries."}')
    assert parsed.summary == "It covered invented bakeries."
    assert parsed.term_claims is None
    with pytest.raises(InvalidReply):
        prompts.parse_death('{"summary": " "}')
