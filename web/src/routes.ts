/** A non-negative integer search parameter, or `fallback`. */
export function intParam(params: URLSearchParams, name: string, fallback: number): number;
export function intParam(params: URLSearchParams, name: string): number | undefined;
export function intParam(params: URLSearchParams, name: string, fallback?: number) {
  const raw = params.get(name);
  if (raw === null || !/^\d+$/.test(raw)) return fallback;
  return Number(raw);
}

const run = (name: string) => `/runs/${encodeURIComponent(name)}`;

/** Paths of the UI's pages, relative to its base. */
export const href = {
  topics: (name: string) => `${run(name)}/topics`,
  topic: (name: string, topicId: number) => `${run(name)}/topics/${topicId}`,
  timeline: (name: string) => `${run(name)}/timeline`,
  shifts: (name: string) => `${run(name)}/shifts`,
  shift: (name: string, shiftId: number) => `${run(name)}/shifts/${shiftId}`,
  article: (articleId: number) => `/articles/${articleId}`,
};

/** Paths of the API's endpoints for a run. */
export const runApi = (name: string, suffix = "") => `${run(name)}${suffix}`;
