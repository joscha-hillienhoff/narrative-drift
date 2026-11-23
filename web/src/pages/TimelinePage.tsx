import { useState } from "react";
import { Link, useParams, useSearchParams } from "react-router";

import { apiPath, type Timeline } from "../api";
import { PageHeader, SignalBadge } from "../components/Bits";
import { Empty, ErrorState, Loading } from "../components/States";
import { ChartLegend, TimelineChart, type Marker, type Series } from "../components/TimelineChart";
import { count, day, decimal, topicName } from "../format";
import { useLayout } from "../layoutContext";
import { href, runApi } from "../routes";
import { useApi } from "../useApi";

/** At most this many topics are drawn, one categorical colour each. */
const MAX_TOPICS = 8;
const DEFAULT_TOPICS = 5;
const DATE = /^\d{4}-\d{2}-\d{2}$/;

/**
 * Colour slots that stay with their topic: a topic keeps its slot while it is shown, and a newly
 * shown topic takes the lowest free one.
 */
function useStableSlots(ids: number[]): Map<number, number> {
  const [slots, setSlots] = useState(() => new Map<number, number>());
  const next = new Map<number, number>();
  for (const id of ids) {
    const slot = slots.get(id);
    if (slot !== undefined) next.set(id, slot);
  }
  for (const id of ids) {
    if (next.has(id)) continue;
    const used = new Set(next.values());
    let slot = 1;
    while (used.has(slot)) slot += 1;
    next.set(id, slot);
  }
  const changed = next.size !== slots.size || [...next].some(([id, s]) => slots.get(id) !== s);
  if (changed) setSlots(next);
  return next;
}

function shiftDays(iso: string, days: number): string {
  return new Date(new Date(iso).getTime() + days * 86_400_000).toISOString().slice(0, 10);
}

export function TimelinePage() {
  const { run = "" } = useParams();
  const { runs } = useLayout();
  const [params, setParams] = useSearchParams();
  const since = DATE.test(params.get("since") ?? "") ? params.get("since") : null;
  const until = DATE.test(params.get("until") ?? "") ? params.get("until") : null;
  const chosen = params
    .getAll("topic")
    .filter((value) => /^\d+$/.test(value))
    .map(Number)
    .slice(0, MAX_TOPICS);
  const [filter, setFilter] = useState("");

  const timeline = useApi<Timeline>(apiPath(runApi(run, "/timeline"), { since, until }));
  const data = timeline.data ?? timeline.previous;
  const runSummary = runs.data?.find((r) => r.name === run);

  const ranked = data ? [...data.topics].sort((a, b) => b.article_count - a.article_count) : [];
  const shown = chosen.length > 0 ? chosen : ranked.slice(0, DEFAULT_TOPICS).map((t) => t.topic_id);
  const slots = useStableSlots(shown);

  const setParam = (updates: Record<string, string | string[] | null>) => {
    const next = new URLSearchParams(params);
    for (const [name, value] of Object.entries(updates)) {
      next.delete(name);
      for (const item of value === null ? [] : Array.isArray(value) ? value : [value]) {
        next.append(name, item);
      }
    }
    setParams(next, { replace: true });
  };
  const toggleTopic = (topicId: number) => {
    const next = shown.includes(topicId)
      ? shown.filter((id) => id !== topicId)
      : [...shown, topicId].slice(0, MAX_TOPICS);
    setParam({ topic: next.map(String) });
  };
  const preset = (days: number | null) => {
    if (days === null || !runSummary) return setParam({ since: null, until: null });
    setParam({ since: shiftDays(runSummary.last_period_end, -days), until: null });
  };

  if (!data) {
    if (timeline.error) {
      return (
        <>
          <PageHeader title="Timeline" eyebrow={`Run ${run}`} />
          <ErrorState message={timeline.error.message} onRetry={timeline.reload} />
        </>
      );
    }
    return (
      <>
        <PageHeader title="Timeline" eyebrow={`Run ${run}`} />
        <Loading label="Loading timeline" />
      </>
    );
  }

  const names = new Map(data.topics.map((t) => [t.topic_id, topicName(t.topic_id, t.label)]));
  const labels = data.checkpoints.map((c) => day(c.period_start));
  const indexOf = new Map(data.checkpoints.map((c, i) => [c.checkpoint_id, i]));
  const series: Series[] = shown
    .filter((id) => names.has(id))
    .map((id) => ({
      id,
      name: names.get(id) ?? `Topic ${id}`,
      slot: slots.get(id) ?? 1,
      values: data.checkpoints.map(
        (c) => c.volumes.find((v) => v.topic_id === id)?.article_count ?? 0,
      ),
    }));
  const visible = new Set(series.map((s) => s.id));
  const shifts = data.shifts.filter((s) => visible.has(s.topic_id));
  const markers: Marker[] = shifts.map((s) => ({
    id: s.signal_id,
    seriesId: s.topic_id,
    index: indexOf.get(s.checkpoint_id) ?? 0,
    type: s.signal_type,
    href: href.shift(run, s.signal_id),
  }));
  const query = filter.trim().toLowerCase();
  const pickable = ranked.filter(
    (t) =>
      query === "" ||
      names.get(t.topic_id)?.toLowerCase().includes(query) ||
      String(t.topic_id) === query,
  );

  return (
    <>
      <PageHeader title="Timeline" eyebrow={`Run ${run}`}>
        <p className="muted">
          Articles per topic and checkpoint, with shift markers at each onset. Select a marker to
          open the shift.
        </p>
      </PageHeader>
      <div className="filters">
        <label>
          <span>From</span>
          <input
            type="date"
            value={since ?? ""}
            onChange={(event) => setParam({ since: event.target.value || null })}
          />
        </label>
        <label>
          <span>To</span>
          <input
            type="date"
            value={until ?? ""}
            onChange={(event) => setParam({ until: event.target.value || null })}
          />
        </label>
        <div className="presets" role="group" aria-label="Date presets">
          <button
            type="button"
            className="button"
            onClick={() => preset(91)}
            disabled={!runSummary}
          >
            Last 3 months
          </button>
          <button
            type="button"
            className="button"
            onClick={() => preset(365)}
            disabled={!runSummary}
          >
            Last year
          </button>
          <button type="button" className="button" onClick={() => preset(null)}>
            All
          </button>
        </div>
        <details className="topic-picker">
          <summary className="button">
            Topics ({series.length} of {MAX_TOPICS})
          </summary>
          <div className="picker-panel">
            <input
              type="search"
              placeholder="Filter topics"
              aria-label="Filter topics"
              value={filter}
              onChange={(event) => setFilter(event.target.value)}
            />
            <ul>
              {pickable.map((t) => {
                const checked = shown.includes(t.topic_id);
                return (
                  <li key={t.topic_id}>
                    <label>
                      <input
                        type="checkbox"
                        checked={checked}
                        disabled={!checked && shown.length >= MAX_TOPICS}
                        onChange={() => toggleTopic(t.topic_id)}
                      />
                      <span>{names.get(t.topic_id)}</span>
                      <span className="muted">{count(t.article_count)}</span>
                    </label>
                  </li>
                );
              })}
            </ul>
          </div>
        </details>
      </div>
      {timeline.error && <ErrorState message={timeline.error.message} onRetry={timeline.reload} />}
      {data.checkpoints.length === 0 ? (
        <Empty title="No checkpoints in this range">
          <p>Widen the date range.</p>
        </Empty>
      ) : series.length === 0 ? (
        <Empty title="No topics selected">
          <p>Choose up to {MAX_TOPICS} topics to draw.</p>
        </Empty>
      ) : (
        <section className="card" aria-label="Topic volumes">
          <ChartLegend series={series} />
          <TimelineChart
            title={`Articles per checkpoint for ${series.map((s) => s.name).join(", ")}`}
            labels={labels}
            series={series}
            markers={markers}
            dimmed={timeline.loading}
          />
          <details className="data-table">
            <summary>Show as table</summary>
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Period</th>
                    {series.map((s) => (
                      <th key={s.id} className="num">
                        {s.name}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {labels.map((label, i) => (
                    <tr key={label}>
                      <td className="nowrap">{label}</td>
                      {series.map((s) => (
                        <td key={s.id} className="num">
                          {count(s.values[i] ?? 0)}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </details>
        </section>
      )}
      <section aria-labelledby="timeline-shifts">
        <h2 id="timeline-shifts">Shifts of the shown topics</h2>
        {shifts.length === 0 ? (
          <Empty title="No shifts in this range" />
        ) : (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Onset</th>
                  <th>Type</th>
                  <th>Topic</th>
                  <th className="num">Score</th>
                </tr>
              </thead>
              <tbody>
                {shifts.map((s) => (
                  <tr key={s.signal_id}>
                    <td className="nowrap">
                      <Link to={href.shift(run, s.signal_id)}>
                        {labels[indexOf.get(s.checkpoint_id) ?? 0]}
                      </Link>
                    </td>
                    <td>
                      <SignalBadge type={s.signal_type} />
                    </td>
                    <td>
                      <Link to={href.topic(run, s.topic_id)}>{names.get(s.topic_id)}</Link>
                    </td>
                    <td className="num">{decimal(s.score)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </>
  );
}
