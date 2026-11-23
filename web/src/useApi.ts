import { useCallback, useEffect, useState } from "react";

import { ApiError, getJson } from "./api";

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

/** Fetch `path` from the API whenever it changes; `null` fetches nothing. */
export function useApi<T>(path: string | null): ApiState<T> {
  const [settled, setSettled] = useState<Settled<T> | null>(null);
  const [attempt, setAttempt] = useState(0);
  const key = path === null ? null : `${attempt} ${path}`;

  useEffect(() => {
    if (path === null || key === null) return;
    const controller = new AbortController();
    getJson<T>(path, controller.signal).then(
      (data) => setSettled({ key, data }),
      (error: unknown) => {
        if (controller.signal.aborted) return;
        const apiError =
          error instanceof ApiError ? error : new ApiError(null, "The response was not readable.");
        setSettled({ key, error: apiError });
      },
    );
    return () => controller.abort();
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
