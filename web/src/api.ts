// Types of the read API's JSON responses, mirroring `src/narrative_drift/api/schemas.py`.
// Datetimes arrive as ISO 8601 strings in UTC.

export type SignalType = "birth" | "death" | "volume" | "drift";
export type TopicStatus = "active" | "retired";
export type KeywordChangeKind = "entered" | "left" | "rose" | "fell";
export type Classification = "content_shift" | "narrative_shift" | "volume_change";

/** In the order the UI lists them. */
export const SIGNAL_TYPES: SignalType[] = ["drift", "volume", "birth", "death"];
export const CLASSIFICATIONS: Classification[] = [
  "content_shift",
  "narrative_shift",
  "volume_change",
];

export interface Page<T> {
  items: T[];
  total: number;
  limit: number;
  offset: number;
}

export interface Keyword {
  term: string;
  weight: number;
}

export interface CheckpointRef {
  id: number;
  run: string;
  period_start: string;
  period_end: string;
}

export interface RunSummary {
  name: string;
  period: string | null;
  embedding_model: string | null;
  checkpoints: number;
  first_period_start: string;
  last_period_end: string;
  signals: number;
  interpreted_signals: number;
}

export interface TopicLabel {
  checkpoint_id: number;
  period_start: string;
  label: string;
  description: string;
  llm_call_id: number;
}

export interface TopicPoint {
  checkpoint_id: number;
  period_start: string;
  period_end: string;
  status: TopicStatus;
  article_count: number;
  macro_id: number | null;
  keywords: Keyword[];
}

export interface TopicDetail {
  run: string;
  topic_id: number;
  label: string | null;
  description: string | null;
  labels: TopicLabel[];
  history: TopicPoint[];
}

export interface ShiftSummary {
  id: number;
  run: string;
  topic_id: number;
  topic_label: string | null;
  signal_type: SignalType;
  score: number;
  checkpoint_id: number;
  period_start: string;
  last_period_start: string;
  interpreted: boolean;
  classification: Classification | null;
  low_grounding: boolean | null;
  /** The interpretation in one text: its summary, else its after or before summary. */
  summary: string | null;
}

export interface ShiftKeyword {
  term: string;
  change: KeywordChangeKind;
  weight_before: number | null;
  weight_after: number | null;
  rank_before: number | null;
  rank_after: number | null;
}

export interface ShiftArticle {
  rank: number;
  article_id: number;
  source: string;
  url: string;
  title: string;
  published_at: string;
  categories: string[];
  distance: number;
  displacement: number | null;
  summary: string | null;
}

export interface GroundingTerm {
  term: string;
  cited_in: number[];
  found_in: number[];
}

export interface Interpretation {
  summary: string | null;
  before_summary: string | null;
  after_summary: string | null;
  classification: Classification | null;
  justification: string | null;
  term_coverage: number | null;
  coverage_disagreements: number | null;
  low_grounding: boolean | null;
  grounding: GroundingTerm[];
  created_at: string;
}

export interface LLMCall {
  id: number;
  provider: string;
  model: string;
  prompt_version: string;
  purpose: string;
  input_tokens: number;
  output_tokens: number;
  cost_usd: number | null;
  latency_ms: number;
  cache_hit: boolean;
}

export interface ShiftDetail extends ShiftSummary {
  reference_checkpoint_id: number | null;
  reference_period_start: string | null;
  details: Record<string, unknown>;
  keywords: ShiftKeyword[];
  articles: ShiftArticle[];
  interpretation: Interpretation | null;
  llm_call: LLMCall | null;
}

export interface Article {
  id: number;
  source: string;
  url: string;
  title: string;
  description: string | null;
  published_at: string;
  categories: string[];
  keywords: string[];
  clean_text: string | null;
  created_at: string;
}

export interface TopicIndexEntry {
  topic_id: number;
  label: string | null;
  description: string | null;
  status: TopicStatus;
  first_period_start: string;
  /** Start of the latest period in which the topic was assigned articles. */
  last_period_start: string;
  article_count: number;
  shifts: number;
  keywords: Keyword[];
}

export interface RunArticle {
  id: number;
  source: string;
  url: string;
  title: string;
  published_at: string;
  excerpt: string | null;
  checkpoint_id: number;
  /** Null for an outlier. */
  topic_id: number | null;
  topic_label: string | null;
}

export interface ArticleAssignment {
  article_id: number;
  checkpoint: CheckpointRef;
  topic_id: number | null;
  topic_label: string | null;
  distance: number | null;
}

export interface PeriodSummary {
  run: string;
  first_published: string | null;
  last_published: string | null;
  articles: number;
  outliers: number;
  topics: { topic_id: number; label: string | null; article_count: number }[];
}

export type SignalCounts = Record<SignalType, number>;

export interface CheckpointDiagnostics {
  checkpoint_id: number;
  period_start: string;
  period_end: string;
  articles: number;
  outliers: number;
  topics: number;
  labelled_share: number | null;
  keyword_stability: number | null;
  shifts: SignalCounts;
}

export interface RunDiagnostics {
  run: string;
  checkpoints: CheckpointDiagnostics[];
}

export interface TopicCheckpointDiagnostics {
  checkpoint_id: number;
  period_start: string;
  status: TopicStatus;
  article_count: number;
  mean_distance: number | null;
  keyword_stability: number | null;
  label_overlap: number | null;
}

export interface Relabel {
  checkpoint_id: number;
  period_start: string;
  label: string;
  previous_label: string | null;
  previous_overlap: number | null;
}

export interface DriverArticle {
  rank: number;
  article_id: number;
  title: string;
  url: string;
  published_at: string;
  distance: number | null;
}

export interface TopicDiagnostics {
  run: string;
  topic_id: number;
  label: string | null;
  keyword_count: number;
  relabel_overlap: number;
  history: TopicCheckpointDiagnostics[];
  relabels: Relabel[];
  driver_checkpoint: CheckpointRef | null;
  drivers: DriverArticle[];
}

export interface LLMUsageRow {
  day: string;
  provider: string;
  model: string;
  purpose: string;
  calls: number;
  cache_hits: number;
  input_tokens: number;
  output_tokens: number;
  cost_usd: number;
  unpriced: number;
}

export interface BriefingSummary {
  day: string;
  headline: string;
  article_count: number;
  outlier_count: number;
  low_grounding: boolean;
}

export interface BriefingTopic {
  rank: number;
  topic_id: number;
  label: string | null;
  article_count: number;
  cited: boolean;
}

export interface BriefingShift extends ShiftSummary {
  rank: number;
  cited: boolean;
}

export interface BriefingArticle {
  rank: number;
  article_id: number;
  title: string;
  published_at: string;
  cited: boolean;
}

export interface BriefingDetail extends BriefingSummary {
  run: string;
  checkpoint: CheckpointRef;
  news_overview: string;
  shifts_summary: string;
  outliers_summary: string;
  unknown_references: number;
  created_at: string;
  topics: BriefingTopic[];
  shifts: BriefingShift[];
  outliers: BriefingArticle[];
  llm_call: LLMCall;
}

export class ApiError extends Error {
  readonly status: number | null;

  constructor(status: number | null, message: string) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

type Param = string | number | undefined | null;

/** `path` with the given query parameters; arrays repeat the key and empty values are left out. */
export function apiPath(path: string, params: Record<string, Param | Param[]> = {}): string {
  const query = new URLSearchParams();
  for (const [key, value] of Object.entries(params)) {
    for (const item of Array.isArray(value) ? value : [value]) {
      if (item !== undefined && item !== null && item !== "") query.append(key, String(item));
    }
  }
  const search = query.toString();
  return search ? `${path}?${search}` : path;
}

function errorMessage(body: unknown, status: number): string {
  const detail = (body as { detail?: unknown } | null)?.detail;
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail) && detail.length > 0) {
    return detail.map((item: { msg?: string }) => item.msg ?? "invalid request").join("; ");
  }
  return `request failed with status ${status}`;
}

/** GET a JSON document from the API, which is served on the same origin as the UI. */
export async function getJson<T>(path: string, signal?: AbortSignal): Promise<T> {
  let response: Response;
  try {
    response = await fetch(path, { signal, headers: { Accept: "application/json" } });
  } catch (error) {
    if (signal?.aborted) throw error;
    throw new ApiError(null, "The API could not be reached.");
  }
  const body: unknown = await response.json().catch(() => null);
  if (!response.ok) throw new ApiError(response.status, errorMessage(body, response.status));
  return body as T;
}
