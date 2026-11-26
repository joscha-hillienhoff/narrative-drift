import { render } from "@testing-library/react";
import { MemoryRouter } from "react-router";
import { vi } from "vitest";

import { App } from "../App";

/** Responses by request path including the query string; anything else is a 404. */
export type Routes = Record<string, unknown>;

/** `path` with its query parameters sorted, so that routes match in any parameter order. */
export function normalise(path: string): string {
  const [base = "", query] = path.split("?");
  if (query === undefined) return base;
  const params = new URLSearchParams(query);
  params.sort();
  return `${base}?${params.toString()}`;
}

/**
 * Replace `fetch` with a stub that answers from `routes` and records each requested path, with
 * its query parameters sorted.
 */
export function mockApi(routes: Routes) {
  const responses = new Map(Object.entries(routes).map(([path, body]) => [normalise(path), body]));
  const requests: string[] = [];
  const fetchStub = vi.fn(async (input: RequestInfo | URL) => {
    const path = normalise(String(input));
    requests.push(path);
    if (responses.has(path)) {
      return new Response(JSON.stringify(responses.get(path)), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    }
    return new Response(JSON.stringify({ detail: `${path} not found` }), { status: 404 });
  });
  vi.stubGlobal("fetch", fetchStub);
  return { requests, fetchStub };
}

export function renderAt(path: string) {
  return render(
    <MemoryRouter initialEntries={[path]}>
      <App />
    </MemoryRouter>,
  );
}
