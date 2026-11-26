import { useCallback, useEffect, useState } from "react";

import { ApiError, apiPath, getJson, type Page } from "./api";

interface Settled<T> {
  key: string;
  data?: T;
  error?: ApiError;
}

export interface ApiState<T> {
  /** The response for the current path; undefined while it loads or after an error. */
  data: T | undefined;
  /** The latest response for any path, kept while a new one loads. */
  previous: T | undefined;
  error: ApiError | undefined;
  loading: boolean;
  reload: () => void;
}

function useLoad<T>(
  path: string | null,
  load: (path: string, signal: AbortSignal) => Promise<T>,
): ApiState<T> {
  const [settled, setSettled] = useState<Settled<T> | null>(null);
  const [attempt, setAttempt] = useState(0);
  const key = path === null ? null : `${attempt} ${path}`;

  useEffect(() => {
    if (path === null || key === null) return;
    const controller = new AbortController();
    load(path, controller.signal).then(
      (data) => setSettled({ key, data }),
      (error: unknown) => {
        if (controller.signal.aborted) return;
        const apiError =
          error instanceof ApiError ? error : new ApiError(null, "The response was not readable.");
        setSettled({ key, error: apiError });
      },
    );
    return () => controller.abort();
    // `load` is a module-level function for each hook below.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [path, key]);

  const reload = useCallback(() => setAttempt((value) => value + 1), []);
  const current = settled !== null && settled.key === key ? settled : null;
  return {
    data: current?.data,
    previous: settled?.data,
    error: current?.error,
    loading: key !== null && current === null,
    reload,
  };
}

/** Fetch `path` from the API whenever it changes; `null` fetches nothing. */
export function useApi<T>(path: string | null): ApiState<T> {
  return useLoad<T>(path, getJson);
}

const PAGE = 200;

/** Every item of a paged list, fetched page by page. */
async function getAllPages<T>(path: string, signal: AbortSignal): Promise<T[]> {
  const [base, query = ""] = path.split("?");
  const params = Object.fromEntries(new URLSearchParams(query));
  const pageAt = (offset: number) =>
    getJson<Page<T>>(apiPath(base ?? path, { ...params, limit: PAGE, offset }), signal);
  const first = await pageAt(0);
  const offsets = [];
  for (let offset = PAGE; offset < first.total; offset += PAGE) offsets.push(offset);
  const rest = await Promise.all(offsets.map(pageAt));
  return [first, ...rest].flatMap((page) => page.items);
}

/** Every item of the paged list at `path` (whose own `limit` and `offset` are replaced). */
export function useAllPages<T>(path: string | null): ApiState<T[]> {
  return useLoad<T[]>(path, getAllPages);
}
