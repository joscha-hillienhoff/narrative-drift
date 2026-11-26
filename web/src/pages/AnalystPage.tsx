import { useState } from "react";
import { useParams } from "react-router";

import { SIGNAL_TYPES, type LLMUsageRow, type RunDiagnostics } from "../api";
import { Band, Card, Stat } from "../components/Bits";
import { KindLegend, Legend, StackedBars, TrendChart } from "../components/Charts";
import { RangeBar } from "../components/RangeBar";
import { Async, Empty, ErrorState, Loading } from "../components/States";
import { compact, count, date, dateTime, day, percent, usd } from "../format";
import { useLayout } from "../layoutContext";
import { HISTORY_PRESETS, type Range } from "../ranges";
import { runApi } from "../routes";
import { useApi } from "../useApi";

const STABILITY = "var(--series-7)";
const LABELLED = "var(--series-1)";
const asPercent = (value: number) => `${Math.round(value * 100)}%`;

function UsageTable({ rows }: { rows: LLMUsageRow[] }) {
  if (rows.length === 0) {
    return (
      <Empty title="No LLM calls recorded">
        <p>
          Labels, interpretations and daily briefings are optional;{" "}
          <code>narrative-drift label</code>, <code>narrative-drift interpret</code> and{" "}
          <code>narrative-drift briefing</code> record every call here.
        </p>
      </Empty>
    );
  }
  const sum = (
    key: "calls" | "cache_hits" | "input_tokens" | "output_tokens" | "cost_usd" | "unpriced",
  ) => rows.reduce((total, row) => total + row[key], 0);
  return (
    <div className="table-wrap">
      <table className="wide-table">
        <thead>
          <tr>
            <th>Day</th>
            <th>Purpose</th>
            <th>Model</th>
            <th className="num">Calls</th>
            <th className="num">Replayed</th>
            <th className="num">Input tokens</th>
            <th className="num">Output tokens</th>
            <th className="num">Cost</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((row) => (
            <tr key={`${row.day} ${row.provider} ${row.model} ${row.purpose}`}>
              <td className="nowrap">{date(row.day, "medium")}</td>
              <td>{row.purpose.replaceAll("_", " ")}</td>
              <td className="nowrap">
                {row.provider} / {row.model}
              </td>
              <td className="num">{count(row.calls)}</td>
              <td className="num">{count(row.cache_hits)}</td>
              <td className="num">{count(row.input_tokens)}</td>
              <td className="num">{count(row.output_tokens)}</td>
              <td className="num">
                {usd(row.cost_usd)}
                {row.unpriced > 0 && <span className="muted"> ({row.unpriced} unpriced)</span>}
              </td>
            </tr>
          ))}
        </tbody>
        <tfoot>
          <tr>
            <th colSpan={3}>Total</th>
            <td className="num">{count(sum("calls"))}</td>
            <td className="num">{count(sum("cache_hits"))}</td>
            <td className="num">{count(sum("input_tokens"))}</td>
            <td className="num">{count(sum("output_tokens"))}</td>
            <td className="num">
              <strong>{usd(sum("cost_usd"))}</strong>
            </td>
          </tr>
        </tfoot>
      </table>
    </div>
  );
}

function Dashboard({ run, diagnostics }: { run: string; diagnostics: RunDiagnostics }) {
  const { runs } = useLayout();
  const usage = useApi<LLMUsageRow[]>("/system/llm-usage");
  const [range, setRange] = useState<Range>({ since: null, until: null });
  const summary = runs.data?.find((r) => r.name === run);
  const all = diagnostics.checkpoints;
  if (all.length === 0) return <Empty title="This run has no checkpoints yet." />;
  const first = day(all[0]!.period_start);
  const last = day(all.at(-1)!.period_start);
  const points = all.filter((p) => {
    const d = day(p.period_start);
    return (range.since === null || d >= range.since) && (range.until === null || d <= range.until);
  });
  const latestInRange = points.at(-1);
  const shifts = points.reduce(
    (sum, p) => sum + SIGNAL_TYPES.reduce((s, type) => s + p.shifts[type], 0),
    0,
  );
  const tokens = (usage.data ?? []).reduce((sum, r) => sum + r.input_tokens + r.output_tokens, 0);
  const calls = (usage.data ?? []).reduce((sum, r) => sum + r.calls, 0);
  const cost = (usage.data ?? []).reduce((sum, r) => sum + r.cost_usd, 0);

  return (
    <div className="page stack">
      <div className="card range-card">
        <RangeBar
          presets={HISTORY_PRESETS}
          first={first}
          last={last}
          value={range}
          onChange={setRange}
        />
      </div>
      <dl className="grid-tiles">
        <Stat
          label="Processed up to"
          value={summary ? date(summary.last_day, "medium") : "-"}
          detail={[
            summary && `updated ${dateTime(summary.updated_at)}`,
            summary?.period && `period: ${summary.period}`,
            summary?.embedding_model,
          ]
            .filter(Boolean)
            .join(" · ")}
        />
        <Stat
          label="Outlier rate"
          value={
            latestInRange && latestInRange.articles > 0
              ? percent(latestInRange.outliers / latestInRange.articles)
              : "-"
          }
          detail={
            latestInRange
              ? `${date(latestInRange.period_start, "short")} · ${count(latestInRange.outliers)} of ${count(latestInRange.articles)} articles`
              : "No data in range"
          }
        />
        <Stat
          label="LLM calls"
          value={usage.data ? count(calls) : "-"}
          detail={usage.data ? `${compact(tokens)} tokens · ${usd(cost)} in total` : "Loading"}
        />
        <Stat
          label="Shift activity"
          value={count(shifts)}
          detail={`shifts in ${count(points.length)} ${points.length === 1 ? "period" : "periods"}`}
        />
      </dl>
      {points.length === 0 ? (
        <Empty title="No checkpoints in the chosen range." />
      ) : (
        <>
          <div className="grid-2 grid-lg">
            <Card eyebrow="Topic model" title="Keyword stability and label coverage">
              <TrendChart
                label="Keyword stability and label coverage per period"
                periods={points.map((p) => p.period_start)}
                domain="unit"
                format={asPercent}
                series={[
                  {
                    name: "Keyword stability",
                    color: STABILITY,
                    values: points.map((p) => p.keyword_stability),
                  },
                  {
                    name: "Labelled topics",
                    color: LABELLED,
                    values: points.map((p) => p.labelled_share),
                  },
                ]}
              />
              <Legend
                items={[
                  { name: "Keyword stability", color: STABILITY },
                  { name: "Labelled topics", color: LABELLED },
                ]}
              />
              <p className="note">
                Mean overlap of each topic&apos;s top keywords with its previous period, and the
                share of active topics with a label.
              </p>
            </Card>
            <Card eyebrow="Trend" title="Shift activity by type">
              <div className="panel">
                <StackedBars
                  label="Shift onsets per period by type"
                  periods={points.map((p) => ({ start: p.period_start, counts: p.shifts }))}
                />
              </div>
              <KindLegend />
            </Card>
          </div>
          <Card eyebrow="Pipeline health" title="Outlier rate over time">
            <TrendChart
              label="Share of articles assigned to no topic per period"
              periods={points.map((p) => p.period_start)}
              domain="unit"
              format={asPercent}
              height={260}
              series={[
                {
                  name: "Outlier rate",
                  color: STABILITY,
                  values: points.map((p) => (p.articles > 0 ? p.outliers / p.articles : null)),
                },
              ]}
            />
            <p className="note">
              The share of each period&apos;s articles the topic model assigned to no topic.
            </p>
          </Card>
        </>
      )}
      <Card eyebrow="LLM cost" title="Token usage by day, purpose and model">
        <p className="note">
          By the day of the call, so it is not filtered by the range above. Replayed and local calls
          cost nothing; paid calls show the cost the provider reported.
        </p>
        {usage.error ? (
          <ErrorState message={usage.error.message} onRetry={usage.reload} />
        ) : usage.data ? (
          <UsageTable rows={usage.data} />
        ) : (
          <Loading label="Loading the ledger" />
        )}
      </Card>
    </div>
  );
}

export function AnalystPage() {
  const { run = "" } = useParams();
  const diagnostics = useApi<RunDiagnostics>(runApi(run, "/diagnostics"));
  return (
    <>
      <Band>
        <div className="band-title">
          <p className="eyebrow eyebrow-accent">Analyst view</p>
          <h1 className="display">Analyst dashboard</h1>
          <p className="lead">
            Pipeline health, topic-model stability, shift activity and LLM cost across the whole
            run.
          </p>
        </div>
      </Band>
      <Async state={diagnostics} label="Loading diagnostics" page>
        {(data) => <Dashboard run={run} diagnostics={data} />}
      </Async>
    </>
  );
}
