import { apiPath } from "./api";

/** A non-negative integer search parameter, or `fallback`. */
export function intParam(params: URLSearchParams, name: string, fallback: number): number;
export function intParam(params: URLSearchParams, name: string): number | undefined;
export function intParam(params: URLSearchParams, name: string, fallback?: number) {
  const raw = params.get(name);
  if (raw === null || !/^\d+$/.test(raw)) return fallback;
  return Number(raw);
}

const DATE = /^\d{4}-\d{2}-\d{2}$/;

/** A `YYYY-MM-DD` search parameter, or null. */
export function dateParam(params: URLSearchParams, name: string): string | null {
  const raw = params.get(name);
  return raw !== null && DATE.test(raw) ? raw : null;
}

const run = (name: string) => `/runs/${encodeURIComponent(name)}`;

/** Filters the articles view can open with. */
export interface ArticleFilter {
  topic?: number;
  since?: string;
  until?: string;
  outliers?: boolean;
}

/** Paths of the UI's pages, relative to its base. */
export const href = {
  timeline: (name: string) => `${run(name)}/timeline`,
  briefings: (name: string) => `${run(name)}/briefings`,
  briefing: (name: string, day: string) => `${run(name)}/briefings/${day}`,
  shifts: (name: string) => `${run(name)}/shifts`,
  shift: (name: string, shiftId: number) => `${run(name)}/shifts/${shiftId}`,
  shiftAnalytics: (name: string, shiftId: number) => `${run(name)}/shifts/${shiftId}/analytics`,
  topics: (name: string) => `${run(name)}/topics`,
  topic: (name: string, topicId: number) => `${run(name)}/topics/${topicId}`,
  topicAnalytics: (name: string, topicId: number) => `${run(name)}/topics/${topicId}/analytics`,
  articles: (name: string, filter: ArticleFilter = {}) =>
    apiPath(`${run(name)}/articles`, {
      topic: filter.topic,
      since: filter.since,
      until: filter.until,
      outliers: filter.outliers ? "1" : undefined,
    }),
  article: (name: string, articleId: number) => `${run(name)}/articles/${articleId}`,
  analyst: (name: string) => `${run(name)}/analyst`,
  userTopics: (name: string) => `${run(name)}/user-topics`,
  userTopic: (name: string, userTopicId: number) => `${run(name)}/user-topics/${userTopicId}`,
  userShift: (name: string, shiftId: number) => `${run(name)}/shifts/user/${shiftId}`,
};

/** Paths of the API's endpoints for a run. */
export const runApi = (name: string, suffix = "") => `${run(name)}${suffix}`;
