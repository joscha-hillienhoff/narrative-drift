import { render } from "@testing-library/react";
import { MemoryRouter } from "react-router";
import { vi } from "vitest";

import { App } from "../App";

/** Responses by request path including the query string; anything else is a 404. */
export type Routes = Record<string, unknown>;

/** Replace `fetch` with a stub that answers from `routes` and records each requested path. */
export function mockApi(routes: Routes) {
  const requests: string[] = [];
  const fetchStub = vi.fn(async (input: RequestInfo | URL) => {
    const path = String(input);
    requests.push(path);
    if (path in routes) {
      return new Response(JSON.stringify(routes[path]), {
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
