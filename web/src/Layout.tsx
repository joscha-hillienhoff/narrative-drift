import { useEffect, useState } from "react";
import { Link, Outlet, useLocation, useMatch, useNavigate } from "react-router";

import type { RunSummary } from "./api";
import type { LayoutContext } from "./layoutContext";
import { href } from "./routes";
import { useApi } from "./useApi";

const SECTIONS = [
  { section: "timeline", label: "Timeline", to: href.timeline },
  { section: "briefings", label: "Briefing", to: href.briefings },
  { section: "shifts", label: "Shifts", to: href.shifts },
  { section: "topics", label: "Topics", to: href.topics },
  { section: "user-topics", label: "Your topics", to: href.userTopics },
  { section: "articles", label: "Articles", to: (run: string) => href.articles(run) },
  { section: "analyst", label: "Analyst", to: href.analyst },
] as const;

type Section = (typeof SECTIONS)[number]["section"];

function sectionOf(pathname: string): Section | null {
  const match = /^\/runs\/[^/]+\/([a-z-]+)/.exec(pathname);
  const found = SECTIONS.find((s) => s.section === match?.[1]);
  return found?.section ?? null;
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

  // A new page starts at the top, as a detail view opened from a list should.
  useEffect(() => {
    window.scrollTo?.({ top: 0, left: 0 });
  }, [pathname]);

  return (
    <div className="app">
      <header className="topbar">
        <div className="topbar-inner">
          <Link to={run === null ? "/" : href.timeline(run)} className="brand">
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
          {run !== null && (
            <nav className="nav" aria-label="Main">
              {SECTIONS.map((link) => (
                <Link
                  key={link.section}
                  to={link.to(run)}
                  aria-current={link.section === section ? "page" : undefined}
                >
                  {link.label}
                </Link>
              ))}
            </nav>
          )}
          {runs.data && runs.data.length > 0 && run !== null && (
            <label className="run-picker">
              <span>Run</span>
              <select
                value={run}
                onChange={(event) => {
                  const target = SECTIONS.find((s) => s.section === section) ?? SECTIONS[0];
                  navigate(target.to(event.target.value));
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
