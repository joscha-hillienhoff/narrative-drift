import { useEffect, useRef, useState } from "react";
import { Link, useNavigate, useParams } from "react-router";

import {
  apiPath,
  isUserShift,
  SIGNAL_TYPES,
  type AnyShift,
  type Page,
  type PeriodSummary,
  type RunSummary,
  type ShiftSummary,
  type UserShiftSummary,
  type UserTopic,
} from "../api";
import { Marker, Pill, Stat, UserTopicBadge } from "../components/Bits";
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
import { dateParam, href, intParam, runApi } from "../routes";
import { shiftKey, shiftTopic } from "../shifts";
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
        {data && data.user_topics.length > 0 && (
          <div className="frequency-list frequency-user">
            <p className="eyebrow">Your topics</p>
            <BarList
              label="Your topics frequency"
              items={data.user_topics.map((t) => ({
                key: `user-${t.user_topic_id}`,
                name: t.name,
                title: `${t.name} (your topic)`,
                value: t.article_count,
                onSelect: () => navigate(href.userTopic(run, t.user_topic_id)),
              }))}
            />
          </div>
        )}
      </aside>
    </section>
  );
}

function ShiftStrip({ shifts, onSelect }: { shifts: AnyShift[]; onSelect: (key: string) => void }) {
  const oldestFirst = [...shifts].reverse();
  return (
    <div className="strip" role="list" aria-label="Shifts in time order">
      <div className="strip-line" aria-hidden="true" />
      {oldestFirst.map((shift) => {
        const key = shiftKey(shift);
        const user = isUserShift(shift);
        return (
          <div role="listitem" key={key} className={user ? "strip-item strip-user" : "strip-item"}>
            <button
              type="button"
              onClick={() => onSelect(key)}
              aria-label={`${signalName(shift.signal_type)} of ${user ? "your topic " : ""}${shiftTopic(shift)} on ${date(shift.period_start, "medium")}`}
            >
              <span className="strip-date">{date(shift.period_start, "medium")}</span>
              <Marker type={shift.signal_type} />
              <span className="strip-topic">{shiftTopic(shift)}</span>
              {user && <span className="strip-tag">Your topic</span>}
            </button>
          </div>
        );
      })}
    </div>
  );
}

/** Shifts of both kinds, newest first; at the same period, detected topics' first. */
function merge(detected: ShiftSummary[], user: UserShiftSummary[]): AnyShift[] {
  return [...detected, ...user].sort(
    (a, b) => Date.parse(b.period_start) - Date.parse(a.period_start),
  );
}

function Results({
  run,
  since,
  until,
  userTopic,
}: {
  run: string;
  since: string;
  until: string;
  userTopic: number | undefined;
}) {
  const shifts = useAllPages<ShiftSummary>(
    userTopic === undefined ? apiPath("/shifts", { run, since, until, order: "desc" }) : null,
  );
  const userShifts = useAllPages<UserShiftSummary>(
    apiPath("/user-topic-shifts", { run, since, until, order: "desc", user_topic_id: userTopic }),
  );
  const [open, setOpen] = useState(true);
  const [highlight, setHighlight] = useState<string | null>(null);
  const timer = useRef<number | undefined>(undefined);
  useEffect(() => () => window.clearTimeout(timer.current), []);

  const select = (key: string) => {
    setOpen(true);
    setHighlight(key);
    window.clearTimeout(timer.current);
    window.setTimeout(() => {
      document.getElementById(key)?.scrollIntoView?.({ behavior: "smooth", block: "center" });
    }, 80);
    timer.current = window.setTimeout(() => setHighlight(null), 2800);
  };

  const error = shifts.error ?? userShifts.error;
  if (error) {
    return (
      <ErrorState
        message={error.message}
        onRetry={() => {
          shifts.reload();
          userShifts.reload();
        }}
      />
    );
  }
  const detected = userTopic === undefined ? shifts.data : [];
  if (!detected || !userShifts.data) return <Loading label="Loading shifts" />;
  const items = merge(detected, userShifts.data);
  if (items.length === 0) return <Empty title="No shifts match the chosen period." />;
  const ofUserTopics = userShifts.data.length;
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
            {ofUserTopics > 0 && (
              <li className="counter-user">
                <strong>{count(ofUserTopics)}</strong> of your topics
              </li>
            )}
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

/** Chips that narrow the timeline to the shifts of one user topic, or show every topic. */
function UserTopicChips({
  run,
  value,
  onChange,
}: {
  run: string;
  value: number | undefined;
  onChange: (id: number | undefined) => void;
}) {
  const topics = useApi<Page<UserTopic>>(apiPath("/user-topics", { limit: 200 }));
  const items = topics.data?.items ?? [];
  return (
    <div className="topic-chips">
      <p className="eyebrow" id="topic-chips">
        Topics
      </p>
      <div className="pills" role="group" aria-labelledby="topic-chips">
        <Pill pressed={value === undefined} onClick={() => onChange(undefined)}>
          All topics
        </Pill>
        {items.map((topic) => (
          <Pill
            key={topic.id}
            className="pill-user"
            pressed={value === topic.id}
            onClick={() => onChange(topic.id)}
          >
            {topic.name}
          </Pill>
        ))}
        <Link className="pill pill-tinted" to={href.userTopics(run)}>
          {items.length === 0 ? "+ Define your own topic" : "Manage topics"}
        </Link>
      </div>
      {value !== undefined && (
        <p className="note">
          <UserTopicBadge /> Only the shifts of{" "}
          {items.find((t) => t.id === value)?.name ?? "this topic"} are shown.
        </p>
      )}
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
  const userTopic = intParam(params, "user_topic");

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
            <UserTopicChips
              run={run}
              value={userTopic}
              onChange={(id) => set({ user_topic: id === undefined ? null : String(id) })}
            />
          </section>
        </div>
      </div>
      <div className="page">
        <div className="filter-bottom">
          {since && until ? (
            <Results run={run} since={since} until={until} userTopic={userTopic} />
          ) : null}
          {runs.data && !summary && <Empty title={`Run ${run} not found`} />}
        </div>
      </div>
    </>
  );
}
