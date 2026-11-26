"""Request and response models of the API; they appear in the generated OpenAPI schema."""

from datetime import date, datetime
from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field, StringConstraints

SignalType = Literal["birth", "death", "volume", "drift"]
TopicStatus = Literal["active", "retired"]
KeywordChangeKind = Literal["entered", "left", "rose", "fell"]
Classification = Literal["content_shift", "narrative_shift", "volume_change"]


class Page[T](BaseModel):
    """One page of a list, with the number of items over all pages."""

    items: list[T]
    total: int
    limit: int
    offset: int


class Keyword(BaseModel):
    term: str
    weight: float = Field(description="c-TF-IDF weight in the topic's keyword state.")


class CheckpointRef(BaseModel):
    id: int
    run: str
    period_start: datetime
    period_end: datetime


class RunSummary(BaseModel):
    name: str
    period: str | None = Field(description="Period length of the run, as recorded in its params.")
    embedding_model: str | None
    checkpoints: int
    first_period_start: datetime
    last_period_end: datetime
    last_day: date = Field(description="Last day of the run's latest period, the last processed.")
    updated_at: datetime = Field(description="When the run's latest checkpoint was written.")
    signals: int
    interpreted_signals: int


class Counts(BaseModel):
    articles: int
    embeddings: int
    runs: int
    checkpoints: int
    topic_labels: int
    signals: int
    interpretations: int
    llm_calls: int


class CostRow(BaseModel):
    provider: str
    model: str
    purpose: str
    calls: int
    cache_hits: int
    input_tokens: int
    output_tokens: int
    cost_usd: float = Field(description="Sum over the calls whose cost is known.")
    unpriced: int = Field(description="Calls without a reported cost.")
    mean_latency_ms: float


class CostSummary(BaseModel):
    rows: list[CostRow]
    calls: int
    cache_hits: int
    input_tokens: int
    output_tokens: int
    cost_usd: float
    unpriced: int


class System(BaseModel):
    version: str
    counts: Counts
    latest_checkpoint: CheckpointRef | None
    costs: CostSummary


class TopicSummary(BaseModel):
    topic_id: int
    status: TopicStatus
    article_count: int = Field(description="Articles assigned to the topic in this checkpoint.")
    macro_id: int | None = Field(description="Macro cluster in this checkpoint; not stable.")
    label: str | None = Field(description="Label in effect at this checkpoint, if generated.")
    description: str | None
    keywords: list[Keyword]


class TopicList(Page[TopicSummary]):
    checkpoint: CheckpointRef


class TopicLabel(BaseModel):
    """A label and the checkpoint it was generated at; it holds until the next one."""

    checkpoint_id: int
    period_start: datetime
    label: str
    description: str
    llm_call_id: int


class TopicPoint(BaseModel):
    checkpoint_id: int
    period_start: datetime
    period_end: datetime
    status: TopicStatus
    article_count: int
    macro_id: int | None
    keywords: list[Keyword]


class TopicDetail(BaseModel):
    run: str
    topic_id: int
    label: str | None = Field(description="Latest label.")
    description: str | None
    labels: list[TopicLabel]
    history: list[TopicPoint] = Field(description="One point per checkpoint, oldest first.")


class ShiftMarker(BaseModel):
    signal_id: int
    topic_id: int
    signal_type: SignalType
    score: float
    checkpoint_id: int = Field(description="Onset checkpoint.")
    last_checkpoint_id: int = Field(description="Latest checkpoint of the episode.")


class TimelineTopic(BaseModel):
    topic_id: int
    label: str | None = Field(description="Latest label in the run.")
    article_count: int = Field(description="Articles over the returned checkpoints.")


class TimelineVolume(BaseModel):
    topic_id: int
    article_count: int


class TimelineCheckpoint(BaseModel):
    checkpoint_id: int
    period_start: datetime
    period_end: datetime
    article_count: int = Field(description="Articles of the period, outliers included.")
    outlier_count: int
    volumes: list[TimelineVolume]


class Timeline(BaseModel):
    run: str
    checkpoints: list[TimelineCheckpoint]
    topics: list[TimelineTopic]
    shifts: list[ShiftMarker] = Field(description="Signals with an onset in the returned range.")


class ShiftSummary(BaseModel):
    id: int
    run: str
    topic_id: int
    topic_label: str | None = Field(description="Label in effect at the onset.")
    signal_type: SignalType
    score: float
    checkpoint_id: int
    period_start: datetime = Field(description="Start of the onset period.")
    last_period_start: datetime = Field(description="Start of the latest period of the episode.")
    interpreted: bool
    classification: Classification | None
    low_grounding: bool | None
    summary: str | None = Field(
        description="The interpretation in one text: its summary, else its after or before summary."
    )


class ShiftKeyword(BaseModel):
    term: str
    change: KeywordChangeKind
    weight_before: float | None
    weight_after: float | None
    rank_before: int | None
    rank_after: int | None


class ShiftArticle(BaseModel):
    rank: int
    article_id: int
    source: str
    url: str
    title: str
    published_at: datetime
    categories: list[str]
    distance: float = Field(description="Distance to the topic's centroid at the onset.")
    displacement: float | None = Field(
        description="Distance along the centroid's movement (drift)."
    )
    summary: str | None = Field(description="The model's summary of the article, if interpreted.")


class GroundingTerm(BaseModel):
    term: str
    cited_in: list[int] = Field(description="IDs of the articles the model cited for the term.")
    found_in: list[int] = Field(description="IDs of the attributed articles containing the term.")


class Interpretation(BaseModel):
    summary: str | None
    before_summary: str | None
    after_summary: str | None
    classification: Classification | None
    justification: str | None
    term_coverage: float | None
    coverage_disagreements: int | None
    low_grounding: bool | None
    grounding: list[GroundingTerm]
    created_at: datetime


class LLMCall(BaseModel):
    id: int
    provider: str
    model: str
    prompt_version: str
    purpose: str
    input_tokens: int
    output_tokens: int
    cost_usd: float | None = Field(description="Null when a paid backend reported no cost.")
    latency_ms: float
    cache_hit: bool


class ShiftDetail(ShiftSummary):
    reference_checkpoint_id: int | None
    reference_period_start: datetime | None
    details: dict[str, Any] = Field(description="Type-specific figures; see docs/schema.md.")
    keywords: list[ShiftKeyword]
    articles: list[ShiftArticle]
    interpretation: Interpretation | None
    llm_call: LLMCall | None = Field(description="Ledger row of the interpretation.")


class Article(BaseModel):
    id: int
    source: str
    url: str
    title: str
    description: str | None
    published_at: datetime
    categories: list[str]
    keywords: list[str] = Field(description="Tags supplied by the source.")
    clean_text: str | None = Field(description="Null until the cleaning step ran.")
    created_at: datetime


class TopicIndexEntry(BaseModel):
    """A topic over the whole run."""

    topic_id: int
    label: str | None = Field(description="Latest label.")
    description: str | None
    status: TopicStatus = Field(description="Status at the topic's latest checkpoint.")
    first_period_start: datetime = Field(description="Start of the topic's first period.")
    last_period_start: datetime = Field(
        description="Start of the latest period in which the topic was assigned articles."
    )
    article_count: int = Field(description="Articles assigned over all checkpoints.")
    shifts: int
    keywords: list[Keyword] = Field(description="Keywords at the topic's latest checkpoint.")


class RunArticle(BaseModel):
    """An article processed by a run, with the topic it was assigned to."""

    id: int
    source: str
    url: str
    title: str
    published_at: datetime
    excerpt: str | None = Field(description="The source's description, else the start of the text.")
    checkpoint_id: int
    topic_id: int | None = Field(description="Null for an outlier.")
    topic_label: str | None = Field(description="Label in effect at the article's checkpoint.")


class ArticleAssignment(BaseModel):
    """Where a run placed an article: a topic of its period's checkpoint, or none."""

    article_id: int
    checkpoint: CheckpointRef
    topic_id: int | None = Field(description="Null for an outlier.")
    topic_label: str | None = Field(description="Label in effect at the checkpoint.")
    distance: float | None = Field(description="Distance to the nearest topic centre.")


class TopicCount(BaseModel):
    topic_id: int
    label: str | None = Field(description="Latest label in the run.")
    article_count: int


class UserTopicCount(BaseModel):
    user_topic_id: int
    name: str
    article_count: int


class PeriodSummary(BaseModel):
    """Articles of a run published within a range of days."""

    run: str
    first_published: datetime | None = Field(description="Earliest article of the whole run.")
    last_published: datetime | None = Field(description="Latest article of the whole run.")
    articles: int
    outliers: int
    topics: list[TopicCount] = Field(
        description="Topics with articles in the range, largest first."
    )
    user_topics: list[UserTopicCount] = Field(
        description="User topics with matched articles in the range, largest first."
    )


class SignalCounts(BaseModel):
    birth: int = 0
    death: int = 0
    volume: int = 0
    drift: int = 0


class CheckpointDiagnostics(BaseModel):
    checkpoint_id: int
    period_start: datetime
    period_end: datetime
    articles: int
    outliers: int
    topics: int = Field(description="Active topics at the checkpoint.")
    labelled_share: float | None = Field(
        description="Share of active topics with a label in effect; null without active topics."
    )
    keyword_stability: float | None = Field(
        description=(
            "Mean Jaccard overlap of each topic's top keywords with its previous checkpoint, over "
            "the topics present in both; null at the first checkpoint."
        )
    )
    shifts: SignalCounts = Field(description="Signals with their onset at this checkpoint.")


class RunDiagnostics(BaseModel):
    run: str
    checkpoints: list[CheckpointDiagnostics]


class TopicCheckpointDiagnostics(BaseModel):
    checkpoint_id: int
    period_start: datetime
    status: TopicStatus
    article_count: int
    mean_distance: float | None = Field(
        description="Mean distance of the period's articles to the topic centre."
    )
    keyword_stability: float | None = Field(
        description="Jaccard overlap of the top keywords with the previous checkpoint."
    )
    label_overlap: float | None = Field(
        description="Jaccard overlap of the top keywords with those of the label in effect."
    )


class Relabel(BaseModel):
    checkpoint_id: int
    period_start: datetime
    label: str
    previous_label: str | None
    previous_overlap: float | None = Field(
        description="Overlap of the keywords with the previous label's when this label was made."
    )


class DriverArticle(BaseModel):
    rank: int
    article_id: int
    title: str
    url: str
    published_at: datetime
    distance: float | None


class TopicDiagnostics(BaseModel):
    run: str
    topic_id: int
    label: str | None
    keyword_count: int = Field(description="Top keywords compared by the overlaps.")
    relabel_overlap: float = Field(description="Overlap below which a topic is labelled again.")
    history: list[TopicCheckpointDiagnostics]
    relabels: list[Relabel]
    driver_checkpoint: CheckpointRef | None = Field(
        description="Latest checkpoint in which the topic was assigned articles."
    )
    drivers: list[DriverArticle] = Field(
        description="Articles of that checkpoint nearest the topic centre."
    )


class LLMUsageRow(BaseModel):
    day: date
    provider: str
    model: str
    purpose: str
    calls: int
    cache_hits: int
    input_tokens: int
    output_tokens: int
    cost_usd: float = Field(description="Sum over the calls whose cost is known.")
    unpriced: int


# --- user topics -----------------------------------------------------------------------------

UserSignalType = Literal["volume", "drift"]
_Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=80)]


class UserTopicInput(BaseModel):
    """A user topic's definition, as it is created or replaced."""

    name: _Name
    description: Annotated[str, StringConstraints(strip_whitespace=True, max_length=500)] = ""
    keywords: list[_Name] = Field(
        min_length=1,
        max_length=20,
        description="Words or phrases; an article containing one, ignoring case, matches.",
    )


class UserTopic(BaseModel):
    """A topic defined by a user, independent of any run."""

    id: int
    name: str
    description: str
    keywords: list[str]
    created_at: datetime
    updated_at: datetime


class UserTopicResult(BaseModel):
    """The figures of a user topic's results in a run."""

    run: str
    keyword_articles: int = Field(description="Articles of the run containing a keyword.")
    matched_articles: int = Field(description="Keyword articles and those close to their seed.")
    threshold: float | None = Field(
        description="Cosine distance to the seed up to which articles match; null without a seed."
    )
    shifts: int
    first_period_start: datetime | None = Field(description="Start of the first matched period.")
    last_period_start: datetime | None = Field(
        description="Start of the latest period with matched articles."
    )
    keywords: list[Keyword] = Field(description="Keywords at the latest checkpoint.")
    computed_at: datetime


class UserTopicEntry(UserTopic):
    result: UserTopicResult | None = Field(
        description="Results in the requested run; null without `run` or before they are computed."
    )


class UserTopicPoint(BaseModel):
    checkpoint_id: int
    period_start: datetime
    period_end: datetime
    article_count: int = Field(description="Articles matched in this period.")
    window_articles: int = Field(description="Articles matched in the trailing window.")
    mean_distance: float | None = Field(
        description="Mean distance of the window's articles to the seed."
    )
    keywords: list[Keyword] = Field(description="Keywords of the window's articles.")


class UserTopicDetail(BaseModel):
    topic: UserTopic
    result: UserTopicResult | None = Field(description="Null before it is computed in the run.")
    history: list[UserTopicPoint] = Field(description="Every checkpoint from the first match on.")


class UserTopicArticle(BaseModel):
    """An article matched to a user topic in a run."""

    id: int
    source: str
    url: str
    title: str
    published_at: datetime
    excerpt: str | None = Field(description="The source's description, else the start of the text.")
    checkpoint_id: int
    distance: float = Field(description="Cosine distance to the user topic's seed.")
    keyword_hit: bool = Field(description="Whether the article contains one of the keywords.")


class UserShiftSummary(BaseModel):
    id: int
    run: str
    user_topic_id: int
    user_topic_name: str
    signal_type: UserSignalType
    score: float
    checkpoint_id: int
    period_start: datetime = Field(description="Start of the onset period.")
    last_period_start: datetime = Field(description="Start of the latest period of the episode.")
    interpreted: bool
    classification: Classification | None
    low_grounding: bool | None
    summary: str | None = Field(description="The interpretation's after summary.")


class UserShiftDetail(UserShiftSummary):
    reference_checkpoint_id: int | None
    reference_period_start: datetime | None
    details: dict[str, Any] = Field(description="Type-specific figures; see docs/schema.md.")
    keywords: list[ShiftKeyword]
    articles: list[ShiftArticle] = Field(
        description="Matched articles of the signal's window that explain it best."
    )
    interpretation: Interpretation | None = Field(description="Its `summary` is always null.")
    llm_call: LLMCall | None = Field(description="Ledger row of the interpretation.")


# --- daily briefings -------------------------------------------------------------------------


class BriefingSummary(BaseModel):
    day: date
    headline: str
    article_count: int = Field(description="Articles of the run published on the day.")
    outlier_count: int
    low_grounding: bool = Field(
        description="The reply named an input the prompt did not contain, or none of its inputs."
    )


class BriefingTopic(BaseModel):
    """A detected topic (`topic_id`) or a user topic (`user_topic_id`) among the day's most
    active."""

    rank: int
    topic_id: int | None
    user_topic_id: int | None
    label: str | None = Field(
        description="A detected topic's label in effect at the briefing's checkpoint, or the user "
        "topic's name."
    )
    article_count: int = Field(description="Articles of the topic published on the day.")
    cited: bool = Field(description="The briefing names this input as one it mentions.")


class BriefingShift(ShiftSummary):
    rank: int
    cited: bool


class BriefingUserShift(UserShiftSummary):
    rank: int
    cited: bool


class BriefingArticle(BaseModel):
    rank: int
    article_id: int
    title: str
    published_at: datetime
    cited: bool


class BriefingDetail(BriefingSummary):
    run: str
    checkpoint: CheckpointRef = Field(description="The checkpoint whose period holds the day.")
    news_overview: str
    shifts_summary: str
    outliers_summary: str
    unknown_references: int = Field(
        description="References in the reply that the prompt did not contain."
    )
    created_at: datetime
    topics: list[BriefingTopic] = Field(description="The day's most active topics, the input.")
    shifts: list[BriefingShift | BriefingUserShift] = Field(
        description="Shifts of the trailing window in prompt order: interpreted shifts of "
        "detected topics and shifts of user topics. A user topic's shift that is no longer "
        "detected after the topic was recomputed is left out."
    )
    outliers: list[BriefingArticle] = Field(description="The day's outliers shown to the model.")
    llm_call: LLMCall
