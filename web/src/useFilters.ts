import { useSearchParams } from "react-router";

/** Search parameters as state: `set` replaces some of them and starts again at the first page. */
export function useFilters() {
  const [params, setParams] = useSearchParams();
  const set = (updates: Record<string, string | null>) => {
    const next = new URLSearchParams(params);
    for (const [name, value] of Object.entries(updates)) {
      if (value === null || value === "") next.delete(name);
      else next.set(name, value);
    }
    next.delete("offset");
    setParams(next, { replace: true });
  };
  const reset = () => setParams(new URLSearchParams(), { replace: true });
  return { params, set, reset };
}
