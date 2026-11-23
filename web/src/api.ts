// Types of the read API's JSON responses, mirroring `src/narrative_drift/api/schemas.py`.
// Datetimes arrive as ISO 8601 strings in UTC.

export type SignalType = "birth" | "death" | "volume" | "drift";
export type TopicStatus = "active" | "retired";
export type KeywordChangeKind = "entered" | "left" | "rose" | "fell";
export type Classification = "content_shift" | "narrative_shift" | "volume_change";

export const SIGNAL_TYPES: SignalType[] = ["birth", "death", "volume", "drift"];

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

export interface Counts {
  articles: number;
  embeddings: number;
  runs: number;
  checkpoints: number;
  topic_labels: number;
  signals: number;
  interpretations: number;
  llm_calls: number;
}

export interface CostRow {
  provider: string;
  model: string;
  purpose: string;
  calls: number;
  cache_hits: number;
  input_tokens: number;
  output_tokens: number;
  cost_usd: number;
  unpriced: number;
  mean_latency_ms: number;
}

export interface CostSummary {
  rows: CostRow[];
  calls: number;
  cache_hits: number;
  input_tokens: number;
  output_tokens: number;
  cost_usd: number;
  unpriced: number;
}

export interface System {
  version: string;
  counts: Counts;
  latest_checkpoint: CheckpointRef | null;
  costs: CostSummary;
}

export interface TopicSummary {
  topic_id: number;
  status: TopicStatus;
  article_count: number;
  macro_id: number | null;
  label: string | null;
  description: string | null;
  keywords: Keyword[];
}

export interface TopicList extends Page<TopicSummary> {
  checkpoint: CheckpointRef;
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

export interface ShiftMarker {
  signal_id: number;
  topic_id: number;
  signal_type: SignalType;
  score: number;
  checkpoint_id: number;
  last_checkpoint_id: number;
}

export interface TimelineTopic {
  topic_id: number;
  label: string | null;
  article_count: number;
}

export interface TimelineCheckpoint {
  checkpoint_id: number;
  period_start: string;
  period_end: string;
  article_count: number;
  outlier_count: number;
  volumes: { topic_id: number; article_count: number }[];
}

export interface Timeline {
  run: string;
  checkpoints: TimelineCheckpoint[];
  topics: TimelineTopic[];
  shifts: ShiftMarker[];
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
  url: string;
  title: string;
  published_at: string;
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
