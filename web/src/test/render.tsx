import { render } from "@testing-library/react";
import { MemoryRouter } from "react-router";
import { vi } from "vitest";

import { App } from "../App";

/**
 * Responses by request path including the query string; anything else is a 404. A key may
 * start with a method, as in "POST /user-topics"; one without answers GET requests. A response
 * of `null` answers with 204 No Content.
 */
export type Routes = Record<string, unknown>;

/** `path` with its query parameters sorted, so that routes match in any parameter order. */
export function normalise(path: string): string {
  const [base = "", query] = path.split("?");
  if (query === undefined) return base;
  const params = new URLSearchParams(query);
  params.sort();
  return `${base}?${params.toString()}`;
}

function routeKey(key: string): string {
  const [method, path] = key.includes(" ") ? key.split(" ", 2) : ["GET", key];
  return method === "GET" ? normalise(path!) : `${method} ${normalise(path!)}`;
}

/** A request other than a GET, with its decoded JSON body. */
export interface Sent {
  method: string;
  path: string;
  body: unknown;
}

/**
 * Replace `fetch` with a stub that answers from `routes` and records each requested GET path,
 * with its query parameters sorted, and each other request in `sent`.
 */
export function mockApi(routes: Routes) {
  const responses = new Map(Object.entries(routes).map(([key, body]) => [routeKey(key), body]));
  const requests: string[] = [];
  const sent: Sent[] = [];
  const fetchStub = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const path = normalise(String(input));
    const method = init?.method ?? "GET";
    const key = method === "GET" ? path : `${method} ${path}`;
    if (method === "GET") requests.push(path);
    else sent.push({ method, path, body: init?.body ? JSON.parse(String(init.body)) : undefined });
    if (responses.has(key)) {
      const body = responses.get(key);
      if (body === null) return new Response(null, { status: 204 });
      if (body instanceof Response) return body;
      return new Response(JSON.stringify(body), {
        status: method === "POST" ? 201 : 200,
        headers: { "Content-Type": "application/json" },
      });
    }
    return new Response(JSON.stringify({ detail: `${path} not found` }), { status: 404 });
  });
  vi.stubGlobal("fetch", fetchStub);
  return { requests, sent, fetchStub };
}

export function renderAt(path: string) {
  return render(
    <MemoryRouter initialEntries={[path]}>
      <App />
    </MemoryRouter>,
  );
}
