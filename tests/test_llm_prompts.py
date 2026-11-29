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


BAKERY = prompts.UserTopicContext("Bakery news", "", ["bread", "oven"])


def test_user_drift_prompt_shows_the_definition_and_keywords_before_and_after() -> None:
    prompt = prompts.user_drift_prompt(
        BAKERY, ["bread", "crust"], ["rocket", "bread"], KEYWORDS, ARTICLES
    )
    assert "a topic that a user follows" in prompt
    assert "Topic followed by the user: Bakery news\nIts description: (none)\n" in prompt
    assert "The user defined it by the keywords bread, oven." in prompt
    assert "Top keywords of its articles before the shift: bread, crust\n" in prompt
    assert "Top keywords of its articles after the shift: rocket, bread\n" in prompt
    assert "Keywords that entered the topic: rocket\n" in prompt
    assert "[Article 1] Invented rocket story\nrocket launch orbit" in prompt
    # The reply has the fields of a detected topic's drift and is parsed the same way.
    assert prompt.endswith(prompts.drift_prompt("x", KEYWORDS, ARTICLES).split("\n\n")[-1])
    parsed = prompts.parse_drift(_drift_reply(), KEYWORDS.terms(), {1, 2})
    assert parsed.term_claims == {("rocket", 1)}


def test_user_volume_prompt_compares_with_the_previous_period() -> None:
    described = prompts.UserTopicContext("Bakery news", "Invented bakeries.", ["bread"])
    prompt = prompts.user_volume_prompt(described, "decrease", ["bread"], [], KEYWORDS, [])
    assert "A topic that a user follows received less coverage than usual" in prompt
    assert "Its description: Invented bakeries.\n" in prompt
    assert "Top keywords of its articles in the previous period: bread\n" in prompt
    assert "Top keywords of its articles in this period: (none)\n" in prompt
    assert "most central first:\n(no articles)" in prompt
    assert '"volume_change"' in prompt and '"period_summary"' in prompt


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


SHIFTS = [
    prompts.BriefingShift(
        1,
        "Invented bakeries",
        "drift",
        date(2024, 4, 8),
        classification="content_shift",
        before="Bread and ovens.",
        after="Rockets.",
    ),
    prompts.BriefingShift(
        2,
        "Invented umbrellas",
        "volume",
        date(2024, 4, 8),
        classification="volume_change",
        direction="decrease",
        before="Rain gear.",
        after="Fewer rain gear stories.",
    ),
    prompts.BriefingShift(3, "Invented kites", "birth", date(2024, 4, 15), summary="Kites."),
    prompts.BriefingShift(4, "Invented sleds", "death", date(2024, 4, 15), summary="Sleds."),
]


def _briefing_input(
    shifts: list[prompts.BriefingShift], outliers: int = 1
) -> prompts.BriefingInput:
    return prompts.BriefingInput(
        day=date(2024, 4, 16),
        window_days=7,
        article_count=5,
        outlier_count=outliers,
        topic_count=2,
        topics=[
            prompts.BriefingTopic(1, "Invented bakeries", 3, ["Bread rises", "Ovens heat"]),
            prompts.BriefingTopic(2, "Topic 9 (keywords: kite, wind)", 1, ["Kites fly"]),
        ],
        shifts=shifts,
        outliers=[prompts.BriefingOutlier(1, "An invented one-off story")][:outliers],
    )


def test_briefing_prompt_references_every_input() -> None:
    briefing = _briefing_input(SHIFTS)
    prompt = prompts.briefing_prompt(briefing, synthesis_threshold=3)
    assert "for Tuesday 2024-04-16" in prompt
    assert "5 articles were published: 4 in 2 topics and 1 outlier." in prompt
    assert "- [T1] Invented bakeries (3 articles): Bread rises; Ovens heat" in prompt
    assert "- [T2] Topic 9 (keywords: kite, wind) (1 article): Kites fly" in prompt
    assert (
        "- [S1] Invented bakeries, period starting 2024-04-08: drift, classified as a content "
        "shift (a new event or subject). Before: Bread and ovens. After: Rockets."
    ) in prompt
    assert "[S2] Invented umbrellas, period starting 2024-04-08: volume decrease (less" in prompt
    assert "Usually: Rain gear. In this period: Fewer rain gear stories." in prompt
    assert "[S3] Invented kites, period starting 2024-04-15: new topic. Kites." in prompt
    assert "[S4] Invented sleds, period starting 2024-04-15: topic ended" in prompt
    assert "(1 in total, 1 shown):\n- [O1] An invented one-off story" in prompt
    assert "There are 4 shifts. Open with a compact sentence" in prompt
    assert "German" not in prompt
    assert briefing.references() == {"T1", "T2", "S1", "S2", "S3", "S4", "O1"}


def test_briefing_prompt_marks_user_topics_and_their_uninterpreted_shifts() -> None:
    plain = prompts.briefing_prompt(_briefing_input(SHIFTS), synthesis_threshold=3)
    assert "followed by the user" not in plain

    briefing = _briefing_input(
        [
            *SHIFTS[:1],
            prompts.BriefingShift(
                2,
                "Bakery news",
                "volume",
                date(2024, 4, 15),
                direction="increase",
                user=True,
                gained=["bread", "oven"],
                lost=["flour"],
            ),
            prompts.BriefingShift(3, "Bakery news", "drift", date(2024, 4, 15), user=True),
        ]
    )
    briefing.topics.append(prompts.BriefingTopic(3, "Bakery news", 2, ["Bread rises"], user=True))
    prompt = prompts.briefing_prompt(briefing, synthesis_threshold=3)
    assert "- [T3] Bakery news (followed by the user) (2 articles): Bread rises" in prompt
    assert "Topics marked as followed by the user were defined by the user" in prompt
    assert (
        "- [S2] Bakery news (followed by the user), period starting 2024-04-15: volume increase "
        "(more coverage than usual), not interpreted. Keywords gained: bread, oven; keywords "
        "lost: flour."
    ) in prompt
    assert "period starting 2024-04-15: drift, not interpreted. No keyword changes." in prompt
    assert "Shifts of topics followed by the user that were not interpreted come with" in prompt
    assert briefing.references() == {"T1", "T2", "T3", "S1", "S2", "S3", "O1"}


def test_briefing_prompt_uses_the_interpretation_of_a_user_topics_shift() -> None:
    interpreted = prompts.BriefingShift(
        2,
        "Bakery news",
        "drift",
        date(2024, 4, 15),
        classification="content_shift",
        before="Bread.",
        after="Rockets.",
        user=True,
        gained=["rocket"],
    )
    prompt = prompts.briefing_prompt(_briefing_input([interpreted]), synthesis_threshold=3)
    assert (
        "- [S2] Bakery news (followed by the user), period starting 2024-04-15: drift, classified "
        "as a content shift (a new event or subject). Before: Bread. After: Rockets."
    ) in prompt
    assert "not interpreted" not in prompt
    assert "keyword changes only" not in prompt


def test_briefing_prompt_adapts_to_few_or_no_shifts_and_outliers() -> None:
    few = prompts.briefing_prompt(_briefing_input(SHIFTS[:1]), synthesis_threshold=3)
    assert "There is 1 shift, too few to synthesise." in few
    none = prompts.briefing_prompt(_briefing_input([], outliers=0), synthesis_threshold=3)
    assert "past 7 days (0 in total):\n(none)" in none
    assert "There are no shifts. Write one sentence" in none
    assert "(0 in total, 0 shown):\n(none)" in none
    assert "There are no outlier articles." in none


def test_parse_briefing_drops_unknown_references() -> None:
    reply = json.dumps(
        {
            "headline": " A day of invented bread. ",
            "news_overview": "Bakeries led.",
            "shifts_summary": "One drift.",
            "outliers_summary": "One outlier.",
            "references": ["T1", "[s1]", "T7", "X"],
        }
    )
    parsed = prompts.parse_briefing(reply, {"T1", "T2", "S1"})
    assert parsed.headline == "A day of invented bread."
    assert parsed.references == {"T1", "S1"}
    assert parsed.unknown_references == 2
    for bad in (
        "[]",
        '{"headline": "x", "news_overview": "y", "shifts_summary": "z", "outliers_summary": "w"}',
        '{"headline": "", "news_overview": "y", "shifts_summary": "z", "outliers_summary": "w", '
        '"references": []}',
        '{"headline": "x", "news_overview": "y", "shifts_summary": "z", "outliers_summary": "w", '
        '"references": [1]}',
    ):
        with pytest.raises(InvalidReply):
            prompts.parse_briefing(bad, {"T1"})
