"""Response models of the read API; they appear in the generated OpenAPI schema."""

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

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
    url: str
    title: str
    published_at: datetime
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
