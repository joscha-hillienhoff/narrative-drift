"""Prompts for topic labels, shift interpretations and daily briefings, and parsers for the
replies.

Every prompt asks for a JSON object and names its fields. Articles are referred to by their
rank in the prompt (`[Article N]`), never by a database ID; the caller maps ranks back to the
articles the prompt was built from and drops any rank the model made up. Prompts carry no
scores, weights or z-scores, only the evidence itself.

A prompt's version is part of every stored result and of the replay key, so changing a prompt's
wording means changing its version.
"""

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date
from typing import Any

LABEL_VERSION = "label-v1"
BIRTH_VERSION = "birth-v1"
DEATH_VERSION = "death-v1"
VOLUME_VERSION = "volume-v1"
DRIFT_VERSION = "drift-v1"
USER_VOLUME_VERSION = "user-volume-v1"
USER_DRIFT_VERSION = "user-drift-v1"
BRIEFING_VERSION = "briefing-v2"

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
class UserTopicContext:
    """A user topic's definition: it stands in for the label of a detected topic."""

    name: str
    description: str
    keywords: list[str]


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


_VOLUME_NOTE = (
    "That does not mean the topic changed: it may only be an unusually busy or quiet period for "
    "the same kind of coverage. Do not claim a change unless the articles show one.\n\n"
)
_VOLUME_FIELDS = (
    "Reply with only a JSON object with these fields:\n"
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
_DRIFT_FIELDS = (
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


def volume_prompt(
    context: str, direction: str, keywords: KeywordLists, articles: Sequence[PromptArticle]
) -> str:
    """A volume signal is not necessarily a shift: the prompt allows `volume_change`."""
    amount = "more" if direction == "increase" else "less"
    return (
        f"A news topic received {amount} coverage than usual in one period. {_VOLUME_NOTE}"
        f"Topic: {context}\n\n"
        f"Keyword changes against the previous period:\n{_keyword_lines(keywords)}\n\n"
        f"Articles of the topic in this period, most central first:{_articles_block(articles)}"
        f"\n\n{_VOLUME_FIELDS}"
    )


def drift_prompt(context: str, keywords: KeywordLists, articles: Sequence[PromptArticle]) -> str:
    return (
        "A shift was detected in a news topic: its recent articles moved away from what the "
        "topic covered before.\n\n"
        f"Topic before the shift: {context}\n\n"
        f"{_keyword_lines(keywords)}\n\n"
        "Articles that moved the topic in its new direction, most relevant first:"
        f"{_articles_block(articles)}\n\n{_DRIFT_FIELDS}"
    )


def _user_topic_lines(topic: UserTopicContext) -> str:
    return (
        f"Topic followed by the user: {topic.name}\n"
        f"Its description: {topic.description or '(none)'}\n"
        f"The user defined it by the keywords {_terms(topic.keywords)}. Its articles are those "
        "that contain one of them, and those close in meaning to the articles that do."
    )


def user_volume_prompt(
    topic: UserTopicContext,
    direction: str,
    before: Sequence[str],
    after: Sequence[str],
    keywords: KeywordLists,
    articles: Sequence[PromptArticle],
) -> str:
    """The volume prompt for a user topic: its definition in place of a label, and the top
    keywords of its articles in the previous period (`before`) and in this one (`after`)."""
    amount = "more" if direction == "increase" else "less"
    return (
        f"A topic that a user follows received {amount} coverage than usual in one period. "
        f"{_VOLUME_NOTE}"
        f"{_user_topic_lines(topic)}\n\n"
        f"Top keywords of its articles in the previous period: {_terms(before)}\n"
        f"Top keywords of its articles in this period: {_terms(after)}\n\n"
        f"Keyword changes against the previous period:\n{_keyword_lines(keywords)}\n\n"
        f"Articles of the topic in this period, most central first:{_articles_block(articles)}"
        f"\n\n{_VOLUME_FIELDS}"
    )


def user_drift_prompt(
    topic: UserTopicContext,
    before: Sequence[str],
    after: Sequence[str],
    keywords: KeywordLists,
    articles: Sequence[PromptArticle],
) -> str:
    """The drift prompt for a user topic: its definition in place of a label, and the top
    keywords of its articles in the compared periods, before and after the shift."""
    return (
        "A shift was detected in a topic that a user follows: its recent articles moved away "
        "from what the topic covered before.\n\n"
        f"{_user_topic_lines(topic)}\n\n"
        f"Top keywords of its articles before the shift: {_terms(before)}\n"
        f"Top keywords of its articles after the shift: {_terms(after)}\n\n"
        f"{_keyword_lines(keywords)}\n\n"
        "Articles that moved the topic in its new direction, most relevant first:"
        f"{_articles_block(articles)}\n\n{_DRIFT_FIELDS}"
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


# --- daily briefing --------------------------------------------------------------------------

TOPIC_REF = "T"
SHIFT_REF = "S"
OUTLIER_REF = "O"
_USER_MARK = " (followed by the user)"

_WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
_CLASSIFICATION_NAMES = {
    CONTENT_SHIFT: "a content shift (a new event or subject)",
    NARRATIVE_SHIFT: "a narrative shift (the same subject, framed differently)",
    VOLUME_CHANGE: "a volume change (the usual subject, with more or less coverage)",
}


@dataclass(frozen=True)
class BriefingTopic:
    """One of the day's most active topics, with real headlines rather than summaries. A user
    topic is defined by keywords, so its articles can belong to other topics too."""

    rank: int
    name: str
    article_count: int
    titles: list[str]
    user: bool = False


@dataclass(frozen=True)
class BriefingShift:
    """A shift in the briefing's window. For a detected topic it is interpreted: `before` and
    `after` are set for drift and volume, `summary` for birth and death. A user topic's shift
    (volume or drift) is interpreted like a detected topic's when `after` is set, and else
    described by its keyword changes."""

    rank: int
    topic: str
    signal_type: str
    period_start: date
    classification: str | None = None
    direction: str | None = None
    before: str | None = None
    after: str | None = None
    summary: str | None = None
    user: bool = False
    gained: list[str] = field(default_factory=list)
    """A user topic's keywords that entered or rose."""
    lost: list[str] = field(default_factory=list)
    """A user topic's keywords that left or fell."""

    @property
    def keywords_only(self) -> bool:
        """A user topic's shift without an interpretation."""
        return self.user and self.after is None


@dataclass(frozen=True)
class BriefingOutlier:
    """One of the day's articles that matched no topic."""

    rank: int
    title: str


@dataclass(frozen=True)
class BriefingInput:
    day: date
    window_days: int
    article_count: int
    outlier_count: int
    """Every outlier of the day; `outliers` may show fewer."""
    topic_count: int
    """Topics with at least one article on the day; `topics` shows the most active."""
    topics: list[BriefingTopic]
    shifts: list[BriefingShift]
    outliers: list[BriefingOutlier]

    def references(self) -> set[str]:
        return (
            {f"{TOPIC_REF}{t.rank}" for t in self.topics}
            | {f"{SHIFT_REF}{s.rank}" for s in self.shifts}
            | {f"{OUTLIER_REF}{o.rank}" for o in self.outliers}
        )


@dataclass(frozen=True)
class Briefing:
    headline: str
    news_overview: str
    shifts_summary: str
    outliers_summary: str
    references: set[str]
    """References of the prompt's inputs the briefing says it mentions."""
    unknown_references: int
    """References the reply names that the prompt did not contain; dropped."""


def _counted(n: int, noun: str) -> str:
    return f"{n} {noun}" if n == 1 else f"{n} {noun}s"


def _topics_block(topics: Sequence[BriefingTopic]) -> str:
    if not topics:
        return "(no topic had articles on this day)"
    return "\n".join(
        f"- [{TOPIC_REF}{t.rank}] {t.name}{_USER_MARK if t.user else ''} "
        f"({_counted(t.article_count, 'article')}): " + ("; ".join(t.titles) or "(no headlines)")
        for t in topics
    )


def _user_shift_line(shift: BriefingShift, head: str) -> str:
    if shift.signal_type == "volume":
        amount = "more" if shift.direction == "increase" else "less"
        kind = f"volume {shift.direction} ({amount} coverage than usual)"
    else:
        kind = "drift"
    changes = "; ".join(
        f"{label}: {', '.join(terms)}"
        for label, terms in (("keywords gained", shift.gained), ("keywords lost", shift.lost))
        if terms
    )
    return f"{head}{kind}, not interpreted. " + (
        f"{changes[0].upper()}{changes[1:]}." if changes else "No keyword changes."
    )


def _shift_line(shift: BriefingShift) -> str:
    head = (
        f"- [{SHIFT_REF}{shift.rank}] {shift.topic}{_USER_MARK if shift.user else ''}, "
        f"period starting {shift.period_start}: "
    )
    if shift.keywords_only:
        return _user_shift_line(shift, head)
    classified = (
        f", classified as {_CLASSIFICATION_NAMES[shift.classification]}"
        if shift.classification in _CLASSIFICATION_NAMES
        else ""
    )
    if shift.signal_type == "drift":
        return f"{head}drift{classified}. Before: {shift.before} After: {shift.after}"
    if shift.signal_type == "volume":
        amount = "more" if shift.direction == "increase" else "less"
        return (
            f"{head}volume {shift.direction} ({amount} coverage than usual){classified}. "
            f"Usually: {shift.before} In this period: {shift.after}"
        )
    if shift.signal_type == "birth":
        return f"{head}new topic. {shift.summary}"
    return f"{head}topic ended (it stopped receiving articles). {shift.summary}"


def _shifts_instruction(count: int, window_days: int, synthesis_threshold: int) -> str:
    if count == 0:
        return (
            "There are no shifts. Write one sentence saying that the tracked topics were "
            f"stable over the past {window_days} days, and nothing else."
        )
    if count < synthesis_threshold:
        return (
            f"There {'is 1 shift' if count == 1 else f'are {count} shifts'}, too few to "
            "synthesise. State each plainly in one sentence, naming its topic and what changed. "
            "Do not invent a common thread."
        )
    return (
        f"There are {count} shifts. Open with a compact sentence giving the count and the "
        "topics, then write two to four sentences synthesising them. Point out a common thread "
        "across topics only if the inputs support one; do not force one."
    )


def _outliers_instruction(total: int) -> str:
    if total == 0:
        return (
            "There are no outlier articles. Write one sentence saying that every article of the "
            "day matched a tracked topic."
        )
    return (
        "First a compact sentence with the total number of outliers. Then two to four sentences "
        "on their substance: point out topical overlaps between two or more outliers if there "
        "are any, and any outlier clearly connected to the day's main topics although it was not "
        "assigned to one. Leave out promotional or administrative pieces (event tickets, deal "
        "roundups, sponsored posts) without saying so. Do not list every title; name at most "
        "four."
    )


def briefing_prompt(briefing: BriefingInput, synthesis_threshold: int) -> str:
    day = briefing.day
    shown = len(briefing.outliers)
    outliers = (
        "\n".join(f"- [{OUTLIER_REF}{o.rank}] {o.title}" for o in briefing.outliers) or "(none)"
    )
    shifts = "\n".join(_shift_line(s) for s in briefing.shifts) or "(none)"
    shifts_instruction = _shifts_instruction(
        len(briefing.shifts), briefing.window_days, synthesis_threshold
    )
    user_topics = (
        "Topics marked as followed by the user were defined by the user with keywords. Their "
        "articles can also belong to the other topics, so do not add their counts to the "
        "day's totals.\n\n"
        if any(t.user for t in briefing.topics)
        else ""
    )
    user_shifts = (
        "Shifts of topics followed by the user that were not interpreted come with their keyword "
        "changes only. Describe those only from their kind and keyword changes, and do not guess "
        "their cause.\n\n"
        if any(s.keywords_only for s in briefing.shifts)
        else ""
    )
    return (
        "You are writing a short daily briefing on the news tracked by a narrative-shift "
        f"detection system, for {_WEEKDAYS[day.weekday()]} {day.isoformat()}. You get three "
        "inputs: the day's most active topics with headlines of their articles, the shifts "
        f"detected in the past {briefing.window_days} days, and the day's outlier articles "
        "(articles that matched no tracked topic). Every input has a reference such as [T1], "
        "[S1] or [O1]. Base the briefing only on these inputs: do not add facts, names or "
        "numbers that are not in them.\n\n"
        f"On this day {_counted(briefing.article_count, 'article')} "
        f"{'was' if briefing.article_count == 1 else 'were'} published: "
        f"{briefing.article_count - briefing.outlier_count} in "
        f"{_counted(briefing.topic_count, 'topic')} and "
        f"{_counted(briefing.outlier_count, 'outlier')}.\n\n"
        "The day's most active topics (articles on the day, headlines):\n"
        f"{_topics_block(briefing.topics)}\n\n"
        f"{user_topics}"
        f"Shifts detected in the past {briefing.window_days} days "
        f"({len(briefing.shifts)} in total):\n{shifts}\n\n"
        f"{user_shifts}"
        "The kinds of shift are different claims. A drift means that the subject matter of a "
        "topic changed. A volume change means that the same subject received much more or less "
        "coverage than usual, without any claim that its content changed. A new topic is a "
        "story that started to be covered; an ended topic stopped receiving articles. Do not "
        "describe them in the same terms or blur the distinction.\n\n"
        f"The day's outlier articles ({briefing.outlier_count} in total, {shown} shown):\n"
        f"{outliers}\n\n"
        "Reply with only a JSON object with these fields:\n"
        '"headline": one sentence capturing the character of the day.\n'
        '"news_overview": first a compact sentence naming the busiest topics and their article '
        "counts, then two to four sentences on what those topics covered on the day, drawing "
        "on the headlines rather than restating counts.\n"
        f'"shifts_summary": {shifts_instruction}\n'
        f'"outliers_summary": {_outliers_instruction(briefing.outlier_count)}\n'
        '"references": a list of the references of every input the briefing mentions, such as '
        '["T1", "S2", "O3"]. List only references given above.'
    )


def parse_briefing(content: str, references: set[str]) -> Briefing:
    data = _load(content)
    cited = data.get("references")
    if not isinstance(cited, list) or not all(isinstance(ref, str) for ref in cited):
        raise InvalidReply("field 'references' is not a list of strings")
    named = {ref.strip().strip("[]").upper() for ref in cited}
    return Briefing(
        headline=_text(data, "headline"),
        news_overview=_text(data, "news_overview"),
        shifts_summary=_text(data, "shifts_summary"),
        outliers_summary=_text(data, "outliers_summary"),
        references=named & references,
        unknown_references=len(named - references),
    )
