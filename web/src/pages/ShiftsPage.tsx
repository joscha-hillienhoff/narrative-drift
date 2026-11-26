import { useParams } from "react-router";

import {
  apiPath,
  CLASSIFICATIONS,
  SIGNAL_TYPES,
  type Classification,
  type Page,
  type ShiftSummary,
  type SignalType,
  type TopicIndexEntry,
} from "../api";
import { PageHeader, Pagination, Pill, SearchField } from "../components/Bits";
import { ShiftCards } from "../components/ShiftCards";
import { Async, Empty } from "../components/States";
import { classificationName, count, signalName, topicName } from "../format";
import { intParam, runApi } from "../routes";
import { useAllPages, useApi } from "../useApi";
import { useFilters } from "../useFilters";

const LIMIT = 20;

/** The run's topics by name, for a topic filter. */
export function TopicSelect({
  run,
  value,
  onChange,
}: {
  run: string;
  value: number | undefined;
  onChange: (topicId: string | null) => void;
}) {
  const topics = useAllPages<TopicIndexEntry>(runApi(run, "/topic-index?keywords=0"));
  const sorted = (topics.data ?? [])
    .map((t) => ({ id: t.topic_id, name: topicName(t.topic_id, t.label) }))
    .sort((a, b) => a.name.localeCompare(b.name));
  return (
    <label className="field">
      <span>Topic</span>
      <select
        value={value ?? ""}
        disabled={!topics.data}
        onChange={(event) => onChange(event.target.value || null)}
      >
        <option value="">{topics.data ? "All topics" : "Loading topics..."}</option>
        {sorted.map((t) => (
          <option key={t.id} value={t.id}>
            {t.name}
          </option>
        ))}
        {value !== undefined && topics.data && !sorted.some((t) => t.id === value) && (
          <option value={value}>Topic {value}</option>
        )}
      </select>
    </label>
  );
}

export function SortSelect({
  value,
  onChange,
}: {
  value: "desc" | "asc";
  onChange: (v: string | null) => void;
}) {
  return (
    <label className="field">
      <span>Sort</span>
      <select
        value={value}
        onChange={(event) => onChange(event.target.value === "asc" ? "asc" : null)}
      >
        <option value="desc">Newest first</option>
        <option value="asc">Oldest first</option>
      </select>
    </label>
  );
}

export function ShiftsPage() {
  const { run = "" } = useParams();
  const { params, set, reset } = useFilters();
  const q = params.get("q") ?? "";
  const rawType = params.get("type");
  const type = SIGNAL_TYPES.includes(rawType as SignalType) ? (rawType as SignalType) : null;
  const rawClass = params.get("classification");
  const classification = CLASSIFICATIONS.includes(rawClass as Classification)
    ? (rawClass as Classification)
    : null;
  const topic = intParam(params, "topic");
  const order = params.get("order") === "asc" ? "asc" : "desc";
  const offset = intParam(params, "offset", 0);
  const filtered =
    q !== "" || type !== null || classification !== null || topic !== undefined || order === "asc";

  const shifts = useApi<Page<ShiftSummary>>(
    apiPath("/shifts", {
      run,
      q: q || undefined,
      type,
      classification,
      topic_id: topic,
      order,
      limit: LIMIT,
      offset,
    }),
  );
  const total = shifts.data?.total;

  return (
    <div className="page">
      <PageHeader
        eyebrow="Overview"
        title="All shifts"
        description="Search every detected shift and narrow the list by type, interpretation or topic."
        aside={total === undefined ? null : `${count(total)} ${total === 1 ? "shift" : "shifts"}`}
      />
      <section className="card filters" aria-label="Filters">
        <div className="filter-row">
          <SearchField
            value={q}
            placeholder="Topic, interpretation or type"
            onChange={(value) => set({ q: value })}
          />
          <TopicSelect run={run} value={topic} onChange={(value) => set({ topic: value })} />
          <SortSelect value={order} onChange={(value) => set({ order: value })} />
        </div>
        <div className="filter-row-2">
          <div className="filter-label">
            <span>Types and interpretations</span>
            {filtered && (
              <button type="button" className="link-button" onClick={reset}>
                Reset filters
              </button>
            )}
          </div>
          <div className="chip-groups">
            <div className="pills" role="group" aria-label="Shift type">
              <Pill pressed={type === null} onClick={() => set({ type: null })}>
                All types
              </Pill>
              {SIGNAL_TYPES.map((t) => (
                <Pill
                  key={t}
                  pressed={type === t}
                  className={`pill-kind kind-${t}`}
                  onClick={() => set({ type: t })}
                >
                  <span className="dot" aria-hidden="true" />
                  {signalName(t)}
                </Pill>
              ))}
            </div>
            <div className="pills" role="group" aria-label="Interpretation">
              <Pill pressed={classification === null} onClick={() => set({ classification: null })}>
                All interpretations
              </Pill>
              {CLASSIFICATIONS.map((c) => (
                <Pill
                  key={c}
                  pressed={classification === c}
                  className="pill-class"
                  onClick={() => set({ classification: c })}
                >
                  {classificationName(c)}
                </Pill>
              ))}
            </div>
          </div>
        </div>
      </section>
      <section className="card list-card" aria-labelledby="shift-list">
        <div className="card-head bordered">
          <div>
            <p className="eyebrow">Shift list</p>
            <h2 id="shift-list">Shifts as cards</h2>
          </div>
        </div>
        <Async state={shifts} label="Loading shifts">
          {(page) =>
            page.items.length === 0 ? (
              <Empty title="No shifts found">
                <p>Change the filters to see other shifts.</p>
                {filtered && (
                  <button type="button" className="pill pill-primary" onClick={reset}>
                    Show all shifts
                  </button>
                )}
              </Empty>
            ) : (
              <ShiftCards shifts={page.items} label="Shifts" />
            )
          }
        </Async>
      </section>
      {shifts.data && (
        <Pagination total={shifts.data.total} limit={LIMIT} offset={offset} numbered />
      )}
    </div>
  );
}
