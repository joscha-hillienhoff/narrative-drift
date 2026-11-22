"""Prompts for topic labels and shift interpretations, and parsers for the replies.

Every prompt asks for a JSON object and names its fields. Articles are referred to by their
rank in the prompt (`[Article N]`), never by a database ID; the caller maps ranks back to the
articles the prompt was built from and drops any rank the model made up. Prompts carry no
scores, weights or z-scores, only the evidence itself.

A prompt's version is part of every stored result and of the replay key, so changing a prompt's
wording means changing its version.
"""

import json
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from typing import Any

LABEL_VERSION = "label-v1"
BIRTH_VERSION = "birth-v1"
DEATH_VERSION = "death-v1"
VOLUME_VERSION = "volume-v1"
DRIFT_VERSION = "drift-v1"

MAX_LABEL_LENGTH = 60
MAX_DESCRIPTION_LENGTH = 200

CONTENT_SHIFT = "content_shift"
NARRATIVE_SHIFT = "narrative_shift"
VOLUME_CHANGE = "volume_change"


class InvalidReply(ValueError):
    """A reply is not the JSON object the prompt asked for."""


@dataclass(frozen=True)
class PromptArticle:
    rank: int
    title: str
    text: str


@dataclass(frozen=True)
class KeywordLists:
    """The terms of a signal by kind of change, most changed first."""

    entered: list[str]
    left: list[str]
    rose: list[str]
    fell: list[str]

    def terms(self) -> list[str]:
        return [*self.entered, *self.left, *self.rose, *self.fell]


@dataclass(frozen=True)
class Label:
    label: str
    description: str


@dataclass(frozen=True)
class Interpretation:
    """A parsed interpretation. Which fields are set depends on the signal type."""

    summary: str | None = None
    before_summary: str | None = None
    after_summary: str | None = None
    classification: str | None = None
    justification: str | None = None
    article_summaries: dict[int, str] | None = None
    """Summary per article rank."""
    term_claims: set[tuple[str, int]] | None = None
    """(term, article rank) pairs the model says are discussed; unverified."""


def strip_code_fence(content: str) -> str:
    """Remove a ``` fence around a JSON reply, which some models add despite JSON mode.

    Only a complete pair is removed: a first line starting with ``` and a last line that is
    exactly ```. Anything else is returned stripped but otherwise unchanged.
    """
    stripped = content.strip()
    lines = stripped.splitlines()
    if len(lines) >= 2 and lines[0].startswith("```") and lines[-1].strip() == "```":
        return "\n".join(lines[1:-1])
    return stripped


def _articles_block(articles: Sequence[PromptArticle]) -> str:
    if not articles:
        return "\n(no articles)"
    return "\n".join(f"\n[Article {a.rank}] {a.title}\n{a.text}" for a in articles)


def _terms(terms: Sequence[str]) -> str:
    return ", ".join(terms) or "(none)"


def _keyword_lines(keywords: KeywordLists) -> str:
    return (
        f"Keywords that entered the topic: {_terms(keywords.entered)}\n"
        f"Keywords that left the topic: {_terms(keywords.left)}\n"
        f"Keywords that rose in weight: {_terms(keywords.rose)}\n"
        f"Keywords that fell in weight: {_terms(keywords.fell)}"
    )


_ARTICLE_SUMMARIES_FIELD = (
    '"article_summaries": a list of {"rank": int, "summary": str}, one short summary for each '
    "article above, identified by its [Article N] number.\n"
)
_TERM_COVERAGE_FIELD = (
    '"term_coverage": a list of {"term": str, "article_ranks": [int, ...]}, one entry for every '
    "keyword listed above, naming the articles that discuss it. Use an empty list for a keyword "
    "that no article discusses, and leave no keyword out.\n"
)


def label_prompt(keywords: Sequence[str], titles: Sequence[str]) -> str:
    headlines = "\n".join(f"- {title}" for title in titles)
    return (
        "You are naming a topic: a cluster of news articles that all cover the same ongoing "
        "story.\n\n"
        f"Keywords of the topic, most characteristic first: {_terms(keywords)}\n\n"
        f"Headlines of representative articles:\n{headlines}\n\n"
        "Reply with only a JSON object with exactly these two fields:\n"
        '"label": a short name for the topic, two to four words, without trailing '
        "punctuation.\n"
        f'"description": one sentence of at most {MAX_DESCRIPTION_LENGTH} characters on what '
        "the topic is currently about."
    )


def birth_prompt(keywords: Sequence[str], articles: Sequence[PromptArticle]) -> str:
    return (
        "A new news topic has just formed. It has no earlier history, so describe what it "
        "covers and why it may be appearing now, based only on the material below. Do not "
        "describe a change: there is nothing earlier to compare it with.\n\n"
        f"Keywords of the new topic: {_terms(keywords)}\n\n"
        f"Its first articles, most central first:{_articles_block(articles)}\n\n"
        "Reply with only a JSON object with these fields:\n"
        '"summary": one or two sentences on what the new topic covers and why it may be '
        "appearing now.\n" + _ARTICLE_SUMMARIES_FIELD + _TERM_COVERAGE_FIELD.rstrip("\n")
    )


def death_prompt(
    keywords: Sequence[str],
    first_period: date,
    last_period: date,
    article_counts: Sequence[tuple[date, int]],
) -> str:
    """A retrospective only: the evidence of a death is that articles stopped arriving, so the
    prompt carries no articles and asks for no cause."""
    counts = ", ".join(f"{period.isoformat()}: {n}" for period, n in article_counts) or "(none)"
    return (
        "A news topic has stopped receiving new articles and is considered finished. Write a "
        "short retrospective of what it covered, based only on the material below. Do not "
        "speculate about why it ended: the only evidence is that articles stopped arriving.\n\n"
        f"Keywords of its last period with articles: {_terms(keywords)}\n\n"
        f"It was tracked from {first_period.isoformat()} to {last_period.isoformat()}.\n\n"
        f"Articles per period over its last periods: {counts}\n\n"
        "Reply with only a JSON object with this field:\n"
        '"summary": one or two sentences on what the topic covered, how long it ran and roughly '
        "when its coverage tapered off. Do not state or imply a cause."
    )


def volume_prompt(
    context: str, direction: str, keywords: KeywordLists, articles: Sequence[PromptArticle]
) -> str:
    """A volume signal is not necessarily a shift: the prompt allows `volume_change`."""
    amount = "more" if direction == "increase" else "less"
    return (
        f"A news topic received {amount} coverage than usual in one period. That does not mean "
        "the topic changed: it may only be an unusually busy or quiet period for the same kind "
        "of coverage. Do not claim a change unless the articles show one.\n\n"
        f"Topic: {context}\n\n"
        f"Keyword changes against the previous period:\n{_keyword_lines(keywords)}\n\n"
        f"Articles of the topic in this period, most central first:{_articles_block(articles)}"
        "\n\nReply with only a JSON object with these fields:\n"
        '"baseline_summary": one or two sentences on what the topic usually covers.\n'
        '"period_summary": one or two sentences on what its coverage in this period is about.\n'
        + _ARTICLE_SUMMARIES_FIELD
        + _TERM_COVERAGE_FIELD
        + f'"classification": "{VOLUME_CHANGE}" if the articles cover the usual subject and only '
        f'the amount of coverage changed, "{CONTENT_SHIFT}" if they cover a new event or subject '
        f'the topic did not cover before, or "{NARRATIVE_SHIFT}" if they cover the usual subject '
        "but frame, emphasise or interpret it differently. Choose exactly one.\n"
        '"justification": one or two sentences supporting the classification, citing the '
        "articles by their [Article N] number."
    )


def drift_prompt(context: str, keywords: KeywordLists, articles: Sequence[PromptArticle]) -> str:
    return (
        "A shift was detected in a news topic: its recent articles moved away from what the "
        "topic covered before.\n\n"
        f"Topic before the shift: {context}\n\n"
        f"{_keyword_lines(keywords)}\n\n"
        "Articles that moved the topic in its new direction, most relevant first:"
        f"{_articles_block(articles)}\n\n"
        "Base your answer only on the material above. Reply with only a JSON object with these "
        "fields:\n"
        '"before_summary": one or two sentences on what the topic covered before the shift.\n'
        '"after_summary": one or two sentences on what it covers after the shift.\n'
        + _ARTICLE_SUMMARIES_FIELD
        + _TERM_COVERAGE_FIELD
        + f'"classification": "{CONTENT_SHIFT}" if the articles cover a new event or subject the '
        f'topic did not cover before, or "{NARRATIVE_SHIFT}" if they cover the same event or '
        "subject as before but frame, emphasise or interpret it differently. Choose exactly "
        "one.\n"
        '"justification": one or two sentences supporting the classification, citing the '
        "articles by their [Article N] number."
    )


def _load(content: str) -> dict[str, Any]:
    try:
        data = json.loads(strip_code_fence(content))
    except json.JSONDecodeError as error:
        raise InvalidReply(f"reply is not JSON: {content[:200]!r}") from error
    if not isinstance(data, dict):
        raise InvalidReply(f"reply is not a JSON object: {content[:200]!r}")
    return data


def _text(data: dict[str, Any], field: str, max_length: int | None = None) -> str:
    value = data.get(field)
    if not isinstance(value, str) or not value.strip():
        raise InvalidReply(f"field {field!r} is missing or empty")
    value = value.strip()
    if max_length is not None and len(value) > max_length:
        raise InvalidReply(f"field {field!r} is longer than {max_length} characters")
    return value


def _article_summaries(data: dict[str, Any], ranks: set[int]) -> dict[int, str]:
    items = data.get("article_summaries")
    if not isinstance(items, list):
        raise InvalidReply("field 'article_summaries' is not a list")
    summaries = {}
    try:
        for item in items:
            rank, summary = int(item["rank"]), str(item["summary"]).strip()
            if rank in ranks and summary:
                summaries[rank] = summary
    except (KeyError, TypeError, ValueError) as error:
        raise InvalidReply("malformed entry in 'article_summaries'") from error
    return summaries


def _term_claims(data: dict[str, Any], terms: set[str], ranks: set[int]) -> set[tuple[str, int]]:
    items = data.get("term_coverage")
    if not isinstance(items, list):
        raise InvalidReply("field 'term_coverage' is not a list")
    claims = set()
    try:
        for item in items:
            term = str(item["term"]).strip()
            for rank in item["article_ranks"]:
                if term in terms and int(rank) in ranks:
                    claims.add((term, int(rank)))
    except (KeyError, TypeError, ValueError) as error:
        raise InvalidReply("malformed entry in 'term_coverage'") from error
    return claims


def _classification(data: dict[str, Any], allowed: Sequence[str]) -> str:
    value = data.get("classification")
    if value not in allowed:
        raise InvalidReply(f"classification {value!r} is not one of {list(allowed)}")
    return value


def parse_label(content: str) -> Label:
    data = _load(content)
    return Label(
        label=_text(data, "label", MAX_LABEL_LENGTH),
        description=_text(data, "description", MAX_DESCRIPTION_LENGTH),
    )


def parse_birth(content: str, terms: Sequence[str], ranks: set[int]) -> Interpretation:
    data = _load(content)
    return Interpretation(
        summary=_text(data, "summary"),
        article_summaries=_article_summaries(data, ranks),
        term_claims=_term_claims(data, set(terms), ranks),
    )


def parse_death(content: str) -> Interpretation:
    return Interpretation(summary=_text(_load(content), "summary"))


def parse_volume(content: str, terms: Sequence[str], ranks: set[int]) -> Interpretation:
    data = _load(content)
    return Interpretation(
        before_summary=_text(data, "baseline_summary"),
        after_summary=_text(data, "period_summary"),
        classification=_classification(data, (VOLUME_CHANGE, CONTENT_SHIFT, NARRATIVE_SHIFT)),
        justification=_text(data, "justification"),
        article_summaries=_article_summaries(data, ranks),
        term_claims=_term_claims(data, set(terms), ranks),
    )


def parse_drift(content: str, terms: Sequence[str], ranks: set[int]) -> Interpretation:
    data = _load(content)
    return Interpretation(
        before_summary=_text(data, "before_summary"),
        after_summary=_text(data, "after_summary"),
        classification=_classification(data, (CONTENT_SHIFT, NARRATIVE_SHIFT)),
        justification=_text(data, "justification"),
        article_summaries=_article_summaries(data, ranks),
        term_claims=_term_claims(data, set(terms), ranks),
    )
