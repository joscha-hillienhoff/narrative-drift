import { useState } from "react";
import { Link, useParams } from "react-router";

import { apiPath, type ShiftSummary, type TopicDetail } from "../api";
import { BackButton, Band, Card, Stat, StatusBadge } from "../components/Bits";
import { KindLegend, TrendChart } from "../components/Charts";
import { RangeBar } from "../components/RangeBar";
import { ShiftCards } from "../components/ShiftCards";
import { Async, Empty, Loading } from "../components/States";
import { count, date, day, signalName, topicTitle } from "../format";
import { HISTORY_PRESETS, type Range } from "../ranges";
import { href, runApi } from "../routes";
import { useAllPages, useApi } from "../useApi";

function VolumeChart({ topic, shifts }: { topic: TopicDetail; shifts: ShiftSummary[] }) {
  const [range, setRange] = useState<Range>({ since: null, until: null });
  const days = topic.history.map((p) => day(p.period_start));
  const first = days[0]!;
  const last = days.at(-1)!;
  const visible = topic.history.filter((_, i) => {
    const d = days[i]!;
    return (range.since === null || d >= range.since) && (range.until === null || d <= range.until);
  });
  const indexOf = new Map(visible.map((p, i) => [p.checkpoint_id, i]));
  return (
    <>
      <RangeBar
        presets={HISTORY_PRESETS}
        first={first}
        last={last}
        value={range}
        onChange={setRange}
      />
      {visible.length === 0 ? (
        <Empty title="No article history in this period." />
      ) : (
        <TrendChart
          label={`Articles per period for ${topicTitle(topic.topic_id, topic.label, [])}`}
          periods={visible.map((p) => p.period_start)}
          series={[
            {
              name: "Articles",
              color: "var(--series-1)",
              values: visible.map((p) => p.article_count),
            },
          ]}
          area
          height={300}
          markers={shifts
            .filter((s) => indexOf.has(s.checkpoint_id))
            .map((s) => ({
              index: indexOf.get(s.checkpoint_id)!,
              type: s.signal_type,
              label: `Shift: ${signalName(s.signal_type)}`,
            }))}
        />
      )}
      <KindLegend />
    </>
  );
}

function Topic({ topic, shifts }: { topic: TopicDetail; shifts: ShiftSummary[] | undefined }) {
  const latest = topic.history.at(-1);
  const total = topic.history.reduce((sum, p) => sum + p.article_count, 0);
  const withArticles = topic.history.filter((p) => p.article_count > 0);
  const labels = [...topic.labels].reverse();
  const newestFirst = shifts ? [...shifts].reverse() : undefined;
  return (
    <>
      <Band>
        <div className="band-actions">
          <BackButton fallback={href.topics(topic.run)} label="Back" />
          <Link className="pill pill-tinted" to={href.topicAnalytics(topic.run, topic.topic_id)}>
            <span aria-hidden="true">▤</span> Analytics
          </Link>
        </div>
        <div className="band-title">
          <div className="badges">
            {latest && <StatusBadge status={latest.status} />}
            <span className="muted">Topic #{topic.topic_id}</span>
          </div>
          <h1 className="display">
            {topic.label ?? topicTitle(topic.topic_id, null, latest?.keywords ?? [])}
          </h1>
          <p className="lead">{topic.description ?? "No description for this topic yet."}</p>
          <dl className="grid-stats">
            <Stat
              label="First detected"
              value={topic.history[0] ? date(topic.history[0].period_start, "medium") : "-"}
            />
            <Stat
              label="Last detected"
              value={withArticles.at(-1) ? date(withArticles.at(-1)!.period_start, "medium") : "-"}
            />
            <Stat label="Assigned articles" value={count(total)} />
            <Stat label="Detected shifts" value={shifts ? count(shifts.length) : "…"} />
          </dl>
        </div>
      </Band>
      <div className="page stack">
        <Card eyebrow="History" title="Article volume and shifts">
          {topic.history.length === 0 ? (
            <Empty title="No checkpoints" />
          ) : (
            <VolumeChart topic={topic} shifts={shifts ?? []} />
          )}
        </Card>
        <Card eyebrow="History" title="Label history">
          {labels.length === 0 ? (
            <Empty title="No label history for this topic.">
              <p>
                Run <code>narrative-drift label</code> to name topics with an LLM.
              </p>
            </Empty>
          ) : (
            <ol className="label-history">
              {labels.map((l, i) => {
                const next = i === 0 ? null : labels[i - 1]!;
                return (
                  <li key={l.checkpoint_id} className="panel">
                    <p>
                      <strong>{l.label}</strong>
                      {i === 0 && <span className="badge status-active">Current</span>}
                    </p>
                    <p className="muted">
                      {next === null
                        ? `Since ${date(l.period_start, "medium")}`
                        : `${date(l.period_start, "medium")} to ${date(next.period_start, "medium")}`}
                    </p>
                    {l.description && <p>{l.description}</p>}
                  </li>
                );
              })}
            </ol>
          )}
        </Card>
        <Card eyebrow="Events" title="Shifts of this topic">
          {newestFirst === undefined ? (
            <Loading label="Loading shifts" />
          ) : newestFirst.length === 0 ? (
            <Empty title="No shifts detected for this topic yet." />
          ) : (
            <ShiftCards
              shifts={newestFirst}
              rail={false}
              showTopic={false}
              label="Shifts of this topic"
            />
          )}
        </Card>
      </div>
    </>
  );
}

export function TopicPage() {
  const { run = "", topicId = "" } = useParams();
  const valid = /^\d+$/.test(topicId);
  const topic = useApi<TopicDetail>(valid ? runApi(run, `/topics/${topicId}`) : null);
  const shifts = useAllPages<ShiftSummary>(
    valid ? apiPath("/shifts", { run, topic_id: topicId }) : null,
  );
  if (!valid) {
    return (
      <div className="page">
        <Empty title="Topic not found" />
      </div>
    );
  }
  return (
    <Async state={topic} label="Loading topic" page>
      {(data) => <Topic key={data.topic_id} topic={data} shifts={shifts.data} />}
    </Async>
  );
}
