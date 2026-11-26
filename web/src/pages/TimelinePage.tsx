import { useEffect, useRef, useState } from "react";
import { useNavigate, useParams } from "react-router";

import {
  apiPath,
  SIGNAL_TYPES,
  type PeriodSummary,
  type RunSummary,
  type ShiftSummary,
} from "../api";
import { Marker, Pill, Stat } from "../components/Bits";
import { BarList } from "../components/Charts";
import { RangeBar } from "../components/RangeBar";
import { ShiftCards } from "../components/ShiftCards";
import { Empty, ErrorState, Loading } from "../components/States";
import {
  addDays,
  count,
  date,
  day,
  mondayOf,
  signalName,
  topicName,
  weekStart,
  weekValue,
} from "../format";
import { useLayout } from "../layoutContext";
import { PERIOD_PRESETS, presetRange } from "../ranges";
import { dateParam, href, runApi } from "../routes";
import { useAllPages, useApi } from "../useApi";
import { useFilters } from "../useFilters";

type Mode = "day" | "week";

function PeriodSummaryCard({ run }: { run: string }) {
  const navigate = useNavigate();
  const { params, set } = useFilters();
  const mode: Mode = params.get("mode") === "week" ? "week" : "day";
  const span = useApi<PeriodSummary>(runApi(run, "/summary"));
  const latest = span.data?.last_published ? day(span.data.last_published) : null;
  const chosen = dateParam(params, "day") ?? latest;
  const start = chosen === null ? null : mode === "week" ? mondayOf(chosen) : chosen;
  const end = start === null ? null : mode === "week" ? addDays(start, 6) : start;
  const summary = useApi<PeriodSummary>(
    start === null ? null : apiPath(runApi(run, "/summary"), { since: start, until: end }),
  );
  const data = summary.data;
  const error = span.error ?? summary.error;
  const range = start !== null && end !== null ? { since: start, until: end } : null;
  const periodLabel =
    start === null || end === null
      ? "No period"
      : mode === "day"
        ? date(start, "medium")
        : `Week ${Number(weekValue(start).slice(-2))} · ${date(start, "short")} to ${date(end, "medium")}`;

  return (
    <section className="card summary-card" aria-labelledby="period-summary">
      <div className="summary-main">
        <div className="summary-head">
          <div>
            <p className="eyebrow">New articles</p>
            <h2 id="period-summary">Period summary</h2>
            <dl className="tiles-inline">
              <Stat label="Articles" value={data ? count(data.articles) : "-"} />
              <Stat label="Topics" value={data ? count(data.topics.length) : "-"} tone="accent" />
              <div className="stat stat-warning">
                <dt>Outliers</dt>
                <dd>
                  <button
                    type="button"
                    className="stat-button"
                    disabled={!data || range === null}
                    onClick={() =>
                      range && navigate(href.articles(run, { ...range, outliers: true }))
                    }
                    aria-label={`Outliers: ${data ? count(data.outliers) : "-"}, show them`}
                  >
                    {data ? count(data.outliers) : "-"}
                  </button>
                </dd>
              </div>
            </dl>
          </div>
          <div className="summary-controls">
            <div className="segmented" role="group" aria-label="Period length">
              <Pill pressed={mode === "day"} onClick={() => set({ mode: null, day: chosen })}>
                Daily
              </Pill>
              <Pill
                pressed={mode === "week"}
                onClick={() => set({ mode: "week", day: chosen && mondayOf(chosen) })}
              >
                Weekly
              </Pill>
            </div>
            {mode === "day" ? (
              <label className="field">
                <span>Day</span>
                <input
                  type="date"
                  value={chosen ?? ""}
                  max={latest ?? undefined}
                  onChange={(event) => event.target.value && set({ day: event.target.value })}
                />
              </label>
            ) : (
              <label className="field">
                <span>Calendar week</span>
                <input
                  type="week"
                  value={chosen ? weekValue(chosen) : ""}
                  max={latest ? weekValue(latest) : undefined}
                  onChange={(event) => {
                    const monday = weekStart(event.target.value);
                    if (monday) set({ day: monday });
                  }}
                />
              </label>
            )}
          </div>
        </div>
        {error ? (
          <ErrorState
            message={error.message}
            onRetry={error === span.error ? span.reload : summary.reload}
          />
        ) : (
          <p className="muted">
            {!data
              ? "Loading the period summary..."
              : data.articles === 0
                ? "No articles in this period."
                : `${count(data.articles)} ${data.articles === 1 ? "article" : "articles"} in ${count(data.topics.length)} ${data.topics.length === 1 ? "topic" : "topics"} in this period.`}
          </p>
        )}
        <p className="note">
          Topics count when at least one article of the period was assigned to them; outliers are
          articles the topic model assigned to none.
        </p>
      </div>
      <aside className="panel frequency" aria-labelledby="topic-frequency">
        <div className="card-head">
          <div>
            <p className="eyebrow">Distribution</p>
            <h3 id="topic-frequency">Topic frequency</h3>
            <p className="note">Articles per topic</p>
          </div>
          <span className="badge">{periodLabel}</span>
        </div>
        <div className="frequency-list">
          {!data ? (
            <Loading label="Loading topics" />
          ) : data.topics.length === 0 ? (
            <p className="state-empty">No topic assignments in this period.</p>
          ) : (
            <BarList
              label="Topic frequency"
              items={data.topics.map((t) => ({
                key: t.topic_id,
                name: topicName(t.topic_id, t.label),
                title: topicName(t.topic_id, t.label),
                value: t.article_count,
                onSelect: () =>
                  range && navigate(href.articles(run, { ...range, topic: t.topic_id })),
              }))}
            />
          )}
        </div>
      </aside>
    </section>
  );
}

function ShiftStrip({
  shifts,
  onSelect,
}: {
  shifts: ShiftSummary[];
  onSelect: (id: number) => void;
}) {
  const oldestFirst = [...shifts].reverse();
  return (
    <div className="strip" role="list" aria-label="Shifts in time order">
      <div className="strip-line" aria-hidden="true" />
      {oldestFirst.map((shift) => (
        <div role="listitem" key={shift.id} className="strip-item">
          <button
            type="button"
            onClick={() => onSelect(shift.id)}
            aria-label={`${signalName(shift.signal_type)} of ${topicName(shift.topic_id, shift.topic_label)} on ${date(shift.period_start, "medium")}`}
          >
            <span className="strip-date">{date(shift.period_start, "medium")}</span>
            <Marker type={shift.signal_type} />
            <span className="strip-topic">{topicName(shift.topic_id, shift.topic_label)}</span>
          </button>
        </div>
      ))}
    </div>
  );
}

function Results({ run, since, until }: { run: string; since: string; until: string }) {
  const shifts = useAllPages<ShiftSummary>(
    apiPath("/shifts", { run, since, until, order: "desc" }),
  );
  const [open, setOpen] = useState(true);
  const [highlight, setHighlight] = useState<number | null>(null);
  const timer = useRef<number | undefined>(undefined);
  useEffect(() => () => window.clearTimeout(timer.current), []);

  const select = (id: number) => {
    setOpen(true);
    setHighlight(id);
    window.clearTimeout(timer.current);
    window.setTimeout(() => {
      document
        .getElementById(`shift-${id}`)
        ?.scrollIntoView?.({ behavior: "smooth", block: "center" });
    }, 80);
    timer.current = window.setTimeout(() => setHighlight(null), 2800);
  };

  if (shifts.error) return <ErrorState message={shifts.error.message} onRetry={shifts.reload} />;
  if (!shifts.data) return <Loading label="Loading shifts" />;
  const items = shifts.data;
  if (items.length === 0) return <Empty title="No shifts match the chosen period." />;
  return (
    <div className="results">
      <section className="card" aria-labelledby="overview">
        <div className="card-head">
          <div>
            <p className="eyebrow">Timeline</p>
            <h2 id="overview">Chronological overview</h2>
          </div>
          <ul className="counters" aria-label="Shifts by type">
            <li>
              <strong>{count(items.length)}</strong> {items.length === 1 ? "shift" : "shifts"}
            </li>
            {SIGNAL_TYPES.map((type) => (
              <li key={type} className={`kind-${type}`}>
                <span className="dot" aria-hidden="true" />
                <strong>{count(items.filter((s) => s.signal_type === type).length)}</strong>{" "}
                {signalName(type)}
              </li>
            ))}
          </ul>
        </div>
        <ShiftStrip shifts={items} onSelect={select} />
      </section>
      <section className="card collapsible" aria-labelledby="card-timeline">
        <button
          type="button"
          className="collapse-toggle"
          aria-expanded={open}
          onClick={() => setOpen(!open)}
        >
          <span>
            <span className="eyebrow">Detail timeline</span>
            <span className="h2" id="card-timeline">
              Shifts as cards
            </span>
          </span>
          <span className="chevron" aria-hidden="true">
            ⌄
          </span>
        </button>
        {open && (
          <div className="collapse-body">
            <ShiftCards shifts={items} highlight={highlight} label="Shift cards" />
          </div>
        )}
      </section>
    </div>
  );
}

export function TimelinePage() {
  const { run = "" } = useParams();
  const { runs } = useLayout();
  const { params, set } = useFilters();
  const summary: RunSummary | undefined = runs.data?.find((r) => r.name === run);
  const first = summary ? day(summary.first_period_start) : null;
  const last = summary ? addDays(day(summary.last_period_end), -1) : null;
  const year = PERIOD_PRESETS[3]!;
  const fallback = first && last ? presetRange(year, first, last) : null;
  const since = dateParam(params, "since") ?? fallback?.since ?? null;
  const until = dateParam(params, "until") ?? fallback?.until ?? null;

  return (
    <>
      <div className="hero">
        <div className="page">
          <h1 className="display">Timeline</h1>
          <p className="lead">
            Follow how the coverage changes: which topics appear, grow, move and fall silent, and
            what the articles behind each shift say.
          </p>
          <PeriodSummaryCard run={run} />
          <section className="card filter-top" aria-labelledby="period-filter">
            <p className="eyebrow" id="period-filter">
              Period
            </p>
            {first && last ? (
              <RangeBar
                presets={PERIOD_PRESETS}
                first={first}
                last={last}
                value={{ since, until }}
                custom
                onChange={(range) => set({ since: range.since, until: range.until })}
              />
            ) : runs.error ? (
              <ErrorState message={runs.error.message} onRetry={runs.reload} />
            ) : (
              <Loading label="Loading the run" />
            )}
          </section>
        </div>
      </div>
      <div className="page">
        <div className="filter-bottom">
          {since && until ? <Results run={run} since={since} until={until} /> : null}
          {runs.data && !summary && <Empty title={`Run ${run} not found`} />}
        </div>
      </div>
    </>
  );
}
