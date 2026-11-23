import { useState } from "react";
import { Link, Outlet, useLocation, useMatch, useNavigate } from "react-router";

import type { RunSummary } from "./api";
import type { LayoutContext } from "./layoutContext";
import { useApi } from "./useApi";

type Section = "topics" | "timeline" | "shifts" | "system" | null;

function sectionOf(pathname: string): Section {
  const match = /^\/runs\/[^/]+\/(topics|timeline|shifts)/.exec(pathname);
  if (match) return match[1] as Section;
  return pathname.startsWith("/system") ? "system" : null;
}

export function Layout() {
  const runs = useApi<RunSummary[]>("/runs");
  const routeRun = useMatch("/runs/:run/*")?.params.run ?? null;
  const [lastRun, setLastRun] = useState<string | null>(null);
  if (routeRun !== null && routeRun !== lastRun) setLastRun(routeRun);
  const fallback = runs.data?.find((r) => r.name === "default") ?? runs.data?.[0];
  const run = routeRun ?? lastRun ?? fallback?.name ?? null;

  const { pathname } = useLocation();
  const navigate = useNavigate();
  const section = sectionOf(pathname);
  const runPath = (name: string, page: string) => `/runs/${encodeURIComponent(name)}/${page}`;

  const links: { section: Section; label: string; to: string }[] = [];
  if (run !== null) {
    links.push(
      { section: "topics", label: "Topics", to: runPath(run, "topics") },
      { section: "timeline", label: "Timeline", to: runPath(run, "timeline") },
      { section: "shifts", label: "Shifts", to: runPath(run, "shifts") },
    );
  }
  links.push({ section: "system", label: "System", to: "/system" });

  return (
    <div className="app">
      <header className="topbar">
        <div className="topbar-inner">
          <Link to="/" className="brand">
            <svg width="20" height="20" viewBox="0 0 32 32" aria-hidden="true">
              <path
                d="M4 22c4 0 5-10 10-10s4 7 7 7 4-8 7-8"
                fill="none"
                stroke="currentColor"
                strokeWidth="3.5"
                strokeLinecap="round"
              />
            </svg>
            narrative-drift
          </Link>
          <nav className="nav" aria-label="Main">
            {links.map((link) => (
              <Link
                key={link.label}
                to={link.to}
                aria-current={link.section === section ? "page" : undefined}
              >
                {link.label}
              </Link>
            ))}
          </nav>
          {runs.data && runs.data.length > 0 && run !== null && (
            <label className="run-picker">
              <span>Run</span>
              <select
                value={run}
                onChange={(event) => {
                  const page = section && section !== "system" ? section : "topics";
                  navigate(runPath(event.target.value, page));
                }}
              >
                {runs.data.map((r) => (
                  <option key={r.name} value={r.name}>
                    {r.name}
                  </option>
                ))}
                {!runs.data.some((r) => r.name === run) && <option value={run}>{run}</option>}
              </select>
            </label>
          )}
        </div>
      </header>
      <main className="content">
        <Outlet context={{ runs, run } satisfies LayoutContext} />
      </main>
    </div>
  );
}
