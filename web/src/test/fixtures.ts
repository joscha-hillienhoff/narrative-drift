// Invented API responses for the tests; the topics and articles are synthetic.

import type {
  Page,
  RunSummary,
  ShiftDetail,
  ShiftSummary,
  System,
  Timeline,
  TopicDetail,
  TopicList,
} from "../api";

const week = (n: number) => new Date(Date.UTC(2024, 0, 1 + 7 * n)).toISOString();

export const runs: RunSummary[] = [
  {
    name: "default",
    period: "week",
    embedding_model: "test-encoder",
    checkpoints: 4,
    first_period_start: week(0),
    last_period_end: week(4),
    signals: 2,
    interpreted_signals: 1,
  },
];

export const topicList: TopicList = {
  items: [
    {
      topic_id: 3,
      status: "active",
      article_count: 42,
      macro_id: 1,
      label: "Solar panel recycling",
      description: "Start-ups that recover materials from old solar panels.",
      keywords: [
        { term: "solar_panel", weight: 0.4 },
        { term: "recycling", weight: 0.3 },
      ],
    },
    {
      topic_id: 7,
      status: "retired",
      article_count: 5,
      macro_id: null,
      label: null,
      description: null,
      keywords: [
        { term: "drone", weight: 0.5 },
        { term: "delivery", weight: 0.2 },
        { term: "warehouse", weight: 0.1 },
        { term: "battery", weight: 0.05 },
      ],
    },
  ],
  total: 2,
  limit: 50,
  offset: 0,
  checkpoint: { id: 4, run: "default", period_start: week(3), period_end: week(4) },
};

export const timeline: Timeline = {
  run: "default",
  checkpoints: [0, 1, 2, 3].map((n) => ({
    checkpoint_id: n + 1,
    period_start: week(n),
    period_end: week(n + 1),
    article_count: 50,
    outlier_count: 3,
    volumes: [
      { topic_id: 3, article_count: [10, 12, 30, 42][n] ?? 0 },
      { topic_id: 7, article_count: [8, 6, 5, 5][n] ?? 0 },
    ],
  })),
  topics: [
    { topic_id: 3, label: "Solar panel recycling", article_count: 94 },
    { topic_id: 7, label: null, article_count: 24 },
  ],
  shifts: [
    {
      signal_id: 11,
      topic_id: 3,
      signal_type: "drift",
      score: 3.1,
      checkpoint_id: 3,
      last_checkpoint_id: 4,
    },
  ],
};

export const shiftSummary: ShiftSummary = {
  id: 11,
  run: "default",
  topic_id: 3,
  topic_label: "Solar panel recycling",
  signal_type: "drift",
  score: 3.1,
  checkpoint_id: 3,
  period_start: week(2),
  last_period_start: week(3),
  interpreted: true,
  classification: "narrative_shift",
  low_grounding: true,
};

export const shiftPage: Page<ShiftSummary> = {
  items: [shiftSummary],
  total: 1,
  limit: 50,
  offset: 0,
};

export const shiftDetail: ShiftDetail = {
  ...shiftSummary,
  reference_checkpoint_id: 1,
  reference_period_start: week(0),
  details: { distance: 0.4213, mean: 0.12, stddev: 0.05, articles: 18 },
  keywords: [
    {
      term: "battery_storage",
      change: "entered",
      weight_before: null,
      weight_after: 0.21,
      rank_before: null,
      rank_after: 2,
    },
    {
      term: "subsidy",
      change: "fell",
      weight_before: 0.3,
      weight_after: 0.1,
      rank_before: 1,
      rank_after: 6,
    },
  ],
  articles: [
    {
      rank: 1,
      article_id: 501,
      url: "https://news.example/solar-storage",
      title: "Example Labs pairs recycled panels with battery storage",
      published_at: "2024-01-16T09:00:00Z",
      distance: 0.31,
      displacement: 0.27,
      summary: "A synthetic summary of the first article.",
    },
  ],
  interpretation: {
    summary: "Coverage moved from subsidies to storage.",
    before_summary: "Articles discussed recycling subsidies.",
    after_summary: "Articles discuss pairing panels with batteries.",
    classification: "narrative_shift",
    justification: "The same companies, framed around storage.",
    term_coverage: 0.625,
    coverage_disagreements: 2,
    low_grounding: true,
    grounding: [
      { term: "battery_storage", cited_in: [501], found_in: [501] },
      { term: "subsidy", cited_in: [501], found_in: [] },
    ],
    created_at: week(4),
  },
  llm_call: {
    id: 9,
    provider: "replay",
    model: "hand-written",
    prompt_version: "interpret-v1",
    purpose: "interpret",
    input_tokens: 1200,
    output_tokens: 180,
    cost_usd: 0.00042,
    latency_ms: 3,
    cache_hit: true,
  },
};

export const topicDetail: TopicDetail = {
  run: "default",
  topic_id: 3,
  label: "Solar panel recycling",
  description: "Start-ups that recover materials from old solar panels.",
  labels: [
    {
      checkpoint_id: 1,
      period_start: week(0),
      label: "Solar panel recycling",
      description: "Start-ups that recover materials from old solar panels.",
      llm_call_id: 4,
    },
  ],
  history: timeline.checkpoints.map((c, n) => ({
    checkpoint_id: c.checkpoint_id,
    period_start: c.period_start,
    period_end: c.period_end,
    status: "active",
    article_count: c.volumes[0]?.article_count ?? 0,
    macro_id: 1,
    keywords:
      n < 2
        ? [
            { term: "solar_panel", weight: 0.4 },
            { term: "subsidy", weight: 0.3 },
          ]
        : [
            { term: "solar_panel", weight: 0.4 },
            { term: "battery_storage", weight: 0.2 },
          ],
  })),
};

export const system: System = {
  version: "0.1.0",
  counts: {
    articles: 1200,
    embeddings: 1200,
    runs: 1,
    checkpoints: 4,
    topic_labels: 2,
    signals: 2,
    interpretations: 1,
    llm_calls: 3,
  },
  latest_checkpoint: topicList.checkpoint,
  costs: {
    rows: [
      {
        provider: "replay",
        model: "hand-written",
        purpose: "interpret",
        calls: 3,
        cache_hits: 3,
        input_tokens: 3600,
        output_tokens: 540,
        cost_usd: 0,
        unpriced: 0,
        mean_latency_ms: 2,
      },
    ],
    calls: 3,
    cache_hits: 3,
    input_tokens: 3600,
    output_tokens: 540,
    cost_usd: 0,
    unpriced: 0,
  },
};
