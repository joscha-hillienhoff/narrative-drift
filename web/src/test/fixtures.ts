// Invented API responses for the tests; the topics and articles are synthetic.

import type {
  Article,
  ArticleAssignment,
  BriefingDetail,
  BriefingSummary,
  CheckpointDiagnostics,
  LLMUsageRow,
  Page,
  PeriodSummary,
  RunArticle,
  RunDiagnostics,
  RunSummary,
  ShiftDetail,
  ShiftSummary,
  TopicDetail,
  TopicDiagnostics,
  TopicIndexEntry,
  UserShiftDetail,
  UserShiftSummary,
  UserTopic,
  UserTopicArticle,
  UserTopicDetail,
  UserTopicEntry,
  UserTopicResult,
} from "../api";

const week = (n: number) => new Date(Date.UTC(2024, 0, 1 + 7 * n)).toISOString();

export const page = <T>(items: T[], total = items.length): Page<T> => ({
  items,
  total,
  limit: 20,
  offset: 0,
});

export const runs: RunSummary[] = [
  {
    name: "default",
    period: "week",
    embedding_model: "test-encoder",
    checkpoints: 4,
    first_period_start: week(0),
    last_period_end: week(4),
    last_day: "2024-01-28",
    updated_at: "2024-01-29T06:15:00Z",
    signals: 2,
    interpreted_signals: 1,
  },
];

export const topicIndex: TopicIndexEntry[] = [
  {
    topic_id: 3,
    label: "Solar panel recycling",
    description: "Start-ups that recover materials from old solar panels.",
    status: "active",
    first_period_start: week(0),
    last_period_start: week(3),
    article_count: 94,
    shifts: 2,
    keywords: [
      { term: "solar_panel", weight: 0.4 },
      { term: "recycling", weight: 0.3 },
    ],
  },
  {
    topic_id: 7,
    label: null,
    description: null,
    status: "retired",
    first_period_start: week(0),
    last_period_start: week(1),
    article_count: 24,
    shifts: 0,
    keywords: [
      { term: "drone", weight: 0.5 },
      { term: "delivery", weight: 0.2 },
      { term: "warehouse", weight: 0.1 },
      { term: "battery", weight: 0.05 },
    ],
  },
];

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
  summary: "Coverage moved from subsidies to storage.",
};

export const birthSummary: ShiftSummary = {
  id: 12,
  run: "default",
  topic_id: 3,
  topic_label: "Solar panel recycling",
  signal_type: "birth",
  score: 1,
  checkpoint_id: 1,
  period_start: week(0),
  last_period_start: week(0),
  interpreted: false,
  classification: null,
  low_grounding: null,
  summary: null,
};

/** Both shifts, newest first. */
export const shifts: ShiftSummary[] = [shiftSummary, birthSummary];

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
      source: "example-news",
      categories: ["Energy", "Climate"],
      published_at: "2024-01-16T09:00:00Z",
      distance: 0.31,
      displacement: 0.27,
      summary: "A synthetic summary of the first article.",
    },
    {
      rank: 2,
      article_id: 502,
      url: "https://news.example/storage-grant",
      title: "A storage grant for a recycling plant",
      source: "example-news",
      categories: ["Energy"],
      published_at: "2024-01-18T12:00:00Z",
      distance: 0.35,
      displacement: 0.2,
      summary: "A synthetic summary of the second article.",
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
      { term: "subsidy", cited_in: [501, 502], found_in: [502] },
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

const volumes = [10, 12, 30, 42];

export const topicDetail: TopicDetail = {
  run: "default",
  topic_id: 3,
  label: "Solar panel recycling",
  description: "Start-ups that recover materials from old solar panels.",
  labels: [
    {
      checkpoint_id: 1,
      period_start: week(0),
      label: "Panel recycling start-ups",
      description: "Young companies that take apart old solar panels.",
      llm_call_id: 4,
    },
    {
      checkpoint_id: 3,
      period_start: week(2),
      label: "Solar panel recycling",
      description: "Start-ups that recover materials from old solar panels.",
      llm_call_id: 5,
    },
  ],
  history: volumes.map((count, n) => ({
    checkpoint_id: n + 1,
    period_start: week(n),
    period_end: week(n + 1),
    status: "active",
    article_count: count,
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

export const topicDiagnostics: TopicDiagnostics = {
  run: "default",
  topic_id: 3,
  label: "Solar panel recycling",
  keyword_count: 15,
  relabel_overlap: 0.5,
  history: volumes.map((count, n) => ({
    checkpoint_id: n + 1,
    period_start: week(n),
    status: "active",
    article_count: count,
    mean_distance: 0.3 + n / 100,
    keyword_stability: n === 0 ? null : [1, 0.6, 0.85][n - 1]!,
    label_overlap: [1, 0.8, 1, 0.9][n]!,
  })),
  relabels: [
    {
      checkpoint_id: 1,
      period_start: week(0),
      label: "Panel recycling start-ups",
      previous_label: null,
      previous_overlap: null,
    },
    {
      checkpoint_id: 3,
      period_start: week(2),
      label: "Solar panel recycling",
      previous_label: "Panel recycling start-ups",
      previous_overlap: 0.42,
    },
  ],
  driver_checkpoint: { id: 4, run: "default", period_start: week(3), period_end: week(4) },
  drivers: [
    {
      rank: 1,
      article_id: 601,
      title: "Recycled silicon finds a second market",
      url: "https://news.example/silicon",
      published_at: "2024-01-23T08:00:00Z",
      distance: 0.112,
    },
  ],
};

export const runSummary: PeriodSummary = {
  run: "default",
  first_published: "2024-01-01T06:00:00Z",
  last_published: "2024-01-27T10:00:00Z",
  articles: 200,
  outliers: 12,
  topics: [],
  user_topics: [],
};

export const daySummary: PeriodSummary = {
  ...runSummary,
  articles: 9,
  outliers: 2,
  topics: [
    { topic_id: 3, label: "Solar panel recycling", article_count: 5 },
    { topic_id: 7, label: null, article_count: 2 },
  ],
  user_topics: [{ user_topic_id: 4, name: "Grid storage", article_count: 3 }],
};

export const runArticles: RunArticle[] = [
  {
    id: 501,
    source: "example-news",
    url: "https://news.example/solar-storage",
    title: "Example Labs pairs recycled panels with battery storage",
    published_at: "2024-01-16T09:00:00Z",
    excerpt: "A recycling start-up now sells storage systems built from old panels.",
    checkpoint_id: 3,
    topic_id: 3,
    topic_label: "Solar panel recycling",
  },
  {
    id: 777,
    source: "example-wire",
    url: "https://wire.example/odd",
    title: "A one-off story the model left alone",
    published_at: "2024-01-17T15:30:00Z",
    excerpt: null,
    checkpoint_id: 3,
    topic_id: null,
    topic_label: null,
  },
];

export const article: Article = {
  id: 501,
  source: "example-news",
  url: "https://news.example/solar-storage",
  title: "Example Labs pairs recycled panels with battery storage",
  description: "A recycling start-up now sells storage.",
  published_at: "2024-01-16T09:00:00Z",
  categories: ["Energy"],
  keywords: ["storage"],
  clean_text: "Example Labs announced a storage product built from recycled panels.",
  created_at: "2024-01-16T10:00:00Z",
};

export const assignment: ArticleAssignment = {
  article_id: 501,
  checkpoint: { id: 3, run: "default", period_start: week(2), period_end: week(3) },
  topic_id: 3,
  topic_label: "Solar panel recycling",
  distance: 0.31,
};

const checkpoint = (n: number, shifts: Partial<CheckpointDiagnostics["shifts"]>) => ({
  checkpoint_id: n + 1,
  period_start: week(n),
  period_end: week(n + 1),
  articles: 50,
  outliers: [5, 4, 10, 3][n]!,
  topics: 2,
  labelled_share: n < 2 ? 0.5 : 1,
  keyword_stability: n === 0 ? null : 0.8,
  shifts: { birth: 0, death: 0, volume: 0, drift: 0, ...shifts },
});

export const runDiagnostics: RunDiagnostics = {
  run: "default",
  checkpoints: [
    checkpoint(0, { birth: 2 }),
    checkpoint(1, {}),
    checkpoint(2, { drift: 1 }),
    checkpoint(3, {}),
  ],
};

export const llmUsage: LLMUsageRow[] = [
  {
    day: "2024-02-01",
    provider: "replay",
    model: "hand-written",
    purpose: "interpret",
    calls: 3,
    cache_hits: 3,
    input_tokens: 3600,
    output_tokens: 540,
    cost_usd: 0,
    unpriced: 0,
  },
  {
    day: "2024-02-02",
    provider: "example",
    model: "small",
    purpose: "topic_label",
    calls: 2,
    cache_hits: 0,
    input_tokens: 800,
    output_tokens: 60,
    cost_usd: 0.0021,
    unpriced: 0,
  },
];

export const userTopic: UserTopic = {
  id: 4,
  name: "Grid storage",
  description: "Batteries that store solar power for the grid.",
  keywords: ["grid storage", "battery"],
  created_at: "2024-02-01T08:00:00Z",
  updated_at: "2024-02-01T08:00:00Z",
};

export const userTopicResult: UserTopicResult = {
  run: "default",
  keyword_articles: 3,
  matched_articles: 5,
  threshold: 0.231,
  shifts: 1,
  first_period_start: "2024-01-08T00:00:00Z",
  last_period_start: "2024-01-15T00:00:00Z",
  keywords: [
    { term: "storage", weight: 0.41 },
    { term: "battery", weight: 0.33 },
  ],
  computed_at: "2024-02-01T08:00:05Z",
};

export const userTopicEntry: UserTopicEntry = { ...userTopic, result: userTopicResult };

export const userTopicDetail: UserTopicDetail = {
  topic: userTopic,
  result: userTopicResult,
  history: [
    {
      checkpoint_id: 11,
      period_start: "2024-01-08T00:00:00Z",
      period_end: "2024-01-15T00:00:00Z",
      article_count: 1,
      window_articles: 1,
      mean_distance: 0.12,
      keywords: [{ term: "battery", weight: 0.5 }],
    },
    {
      checkpoint_id: 12,
      period_start: "2024-01-15T00:00:00Z",
      period_end: "2024-01-22T00:00:00Z",
      article_count: 4,
      window_articles: 5,
      mean_distance: 0.15,
      keywords: [
        { term: "storage", weight: 0.41 },
        { term: "battery", weight: 0.33 },
      ],
    },
  ],
};

export const userTopicArticle: UserTopicArticle = {
  id: 501,
  source: "example-news",
  url: "https://news.example/solar-storage",
  title: "Example Labs pairs recycled panels with battery storage",
  published_at: "2024-01-16T09:00:00Z",
  excerpt: "A pilot stores the output of recycled panels.",
  checkpoint_id: 12,
  distance: 0.08,
  keyword_hit: true,
};

export const userShift: UserShiftSummary = {
  id: 21,
  run: "default",
  user_topic_id: 4,
  user_topic_name: "Grid storage",
  signal_type: "volume",
  score: 3.1,
  checkpoint_id: 12,
  period_start: "2024-01-15T00:00:00Z",
  last_period_start: "2024-01-15T00:00:00Z",
  interpreted: false,
  classification: null,
  low_grounding: null,
  summary: null,
};

/** The same shift of a user topic once the model interpreted it. */
export const interpretedUserShift: UserShiftSummary = {
  ...userShift,
  interpreted: true,
  classification: "volume_change",
  low_grounding: false,
  summary: "More articles on pairing recycled panels with storage.",
};

export const userShiftDetail: UserShiftDetail = {
  ...userShift,
  reference_checkpoint_id: 11,
  reference_period_start: "2024-01-08T00:00:00Z",
  details: { articles: 4, mean: 0.5, stddev: 0.5, direction: "increase" },
  keywords: [
    {
      term: "grid_storage",
      change: "entered",
      weight_before: null,
      weight_after: 0.3,
      rank_before: null,
      rank_after: 2,
    },
  ],
  articles: [
    {
      rank: 1,
      article_id: 501,
      source: "example-news",
      url: "https://news.example/solar-storage",
      title: "Example Labs pairs recycled panels with battery storage",
      published_at: "2024-01-16T09:00:00Z",
      categories: [],
      distance: 0.08,
      displacement: null,
      summary: null,
    },
  ],
  interpretation: null,
  llm_call: null,
};

export const interpretedUserShiftDetail: UserShiftDetail = {
  ...userShiftDetail,
  ...interpretedUserShift,
  interpretation: {
    summary: null,
    before_summary: "Articles followed grid storage pilots.",
    after_summary: "More articles on pairing recycled panels with storage.",
    classification: "volume_change",
    justification: "The usual storage pilots, covered more often [Article 1].",
    term_coverage: 1,
    coverage_disagreements: 0,
    low_grounding: false,
    grounding: [{ term: "grid_storage", cited_in: [501], found_in: [501] }],
    created_at: "2024-01-22T00:00:00Z",
  },
  llm_call: {
    id: 10,
    provider: "replay",
    model: "hand-written",
    prompt_version: "user-volume-v1",
    purpose: "interpret_user_volume",
    input_tokens: 900,
    output_tokens: 150,
    cost_usd: 0,
    latency_ms: 2,
    cache_hit: true,
  },
};

/** Two daily briefings, newest first. */
export const briefings: BriefingSummary[] = [
  {
    day: "2024-01-28",
    headline: "Storage takes over the solar recycling story.",
    article_count: 9,
    outlier_count: 2,
    low_grounding: false,
  },
  {
    day: "2024-01-27",
    headline: "A quiet Saturday for invented panels.",
    article_count: 4,
    outlier_count: 0,
    low_grounding: false,
  },
];

export const briefingDetail: BriefingDetail = {
  ...briefings[0]!,
  run: "default",
  checkpoint: { id: 4, run: "default", period_start: week(3), period_end: week(4) },
  news_overview: "Solar panel recycling led with 6 articles about battery storage.",
  shifts_summary: "One topic drifted from subsidies to storage.",
  outliers_summary: "Two articles matched no topic, one of them on a panel auction.",
  unknown_references: 0,
  created_at: week(5),
  topics: [
    {
      rank: 1,
      topic_id: 3,
      user_topic_id: null,
      label: "Solar panel recycling",
      article_count: 6,
      cited: true,
    },
    {
      rank: 2,
      topic_id: null,
      user_topic_id: userTopic.id,
      label: userTopic.name,
      article_count: 4,
      cited: true,
    },
    { rank: 3, topic_id: 8, user_topic_id: null, label: null, article_count: 1, cited: false },
  ],
  shifts: [
    { ...shiftSummary, rank: 1, cited: true },
    { ...userShift, rank: 2, cited: true },
  ],
  outliers: [
    {
      rank: 1,
      article_id: 601,
      title: "Invented panel auction draws few bidders",
      published_at: "2024-01-28T09:00:00Z",
      cited: true,
    },
    {
      rank: 2,
      article_id: 602,
      title: "Invented event tickets on sale",
      published_at: "2024-01-28T11:00:00Z",
      cited: false,
    },
  ],
  llm_call: {
    id: 21,
    provider: "replay",
    model: "demo-fixture",
    prompt_version: "briefing-v1",
    purpose: "daily_briefing",
    input_tokens: 0,
    output_tokens: 0,
    cost_usd: 0,
    latency_ms: 1,
    cache_hit: true,
  },
};
