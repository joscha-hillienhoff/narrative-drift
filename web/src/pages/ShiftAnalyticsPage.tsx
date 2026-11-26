import { Link, Navigate, useParams } from "react-router";

import type { LLMCall, ShiftDetail, ShiftKeyword, TopicDiagnostics } from "../api";
import {
  BackButton,
  Band,
  Card,
  ChangeBadge,
  GroundingFlag,
  SignalBadge,
  Stat,
} from "../components/Bits";
import { BarList, ColumnBars } from "../components/Charts";
import { NO_INTERPRETATION } from "../components/ShiftCards";
import { Async, Empty, Loading } from "../components/States";
import { count, date, day, daySpan, decimal, percent, term, topicName, usd } from "../format";
import { href, runApi } from "../routes";
import { useApi } from "../useApi";

function tally(values: string[]): { name: string; value: number }[] {
  const counts = new Map<string, number>();
  for (const value of values) counts.set(value, (counts.get(value) ?? 0) + 1);
  return [...counts]
    .map(([name, value]) => ({ name, value }))
    .sort((a, b) => b.value - a.value || a.name.localeCompare(b.name));
}

function weightChange(k: ShiftKeyword): string {
  const side = (v: number | null) => (v === null ? "-" : decimal(v, 3));
  return `${side(k.weight_before)} → ${side(k.weight_after)}`;
}

function rankChange(k: ShiftKeyword): string {
  const side = (v: number | null) => (v === null ? "-" : `#${v}`);
  return `${side(k.rank_before)} → ${side(k.rank_after)}`;
}

export function DriverTable({ diagnostics, run }: { diagnostics: TopicDiagnostics; run: string }) {
  if (diagnostics.drivers.length === 0) return <Empty title="No driver articles for this topic." />;
  return (
    <>
      {diagnostics.driver_checkpoint && (
        <p className="note">
          Articles of the period starting {date(diagnostics.driver_checkpoint.period_start, "long")}{" "}
          nearest the topic centre.
        </p>
      )}
      <div className="table-wrap">
        <table className="wide-table">
          <thead>
            <tr>
              <th>Rank</th>
              <th>Article</th>
              <th>Published</th>
              <th className="num">Distance to centre</th>
            </tr>
          </thead>
          <tbody>
            {diagnostics.drivers.map((d) => (
              <tr key={d.article_id}>
                <td>
                  <strong>#{d.rank}</strong>
                </td>
                <td>
                  <Link to={href.article(run, d.article_id)}>{d.title}</Link>
                </td>
                <td className="nowrap">{date(d.published_at, "medium")}</td>
                <td className="num">{decimal(d.distance, 3)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </>
  );
}

function CallFacts({ call }: { call: LLMCall }) {
  return (
    <dl className="grid-stats">
      <Stat
        label="Model"
        value={`${call.provider} / ${call.model}`}
        detail={`prompt ${call.prompt_version}`}
      />
      <Stat
        label="Tokens"
        value={`${count(call.input_tokens)} in, ${count(call.output_tokens)} out`}
      />
      <Stat
        label="Cost"
        value={usd(call.cost_usd)}
        detail={call.cache_hit ? "replayed" : undefined}
      />
      <Stat label="Latency" value={`${decimal(call.latency_ms, 0)} ms`} />
    </dl>
  );
}

function Analytics({ shift }: { shift: ShiftDetail }) {
  const diagnostics = useApi<TopicDiagnostics>(
    runApi(shift.run, `/topics/${shift.topic_id}/diagnostics`),
  );
  const articles = [...shift.articles].sort((a, b) => a.published_at.localeCompare(b.published_at));
  const days = articles.map((a) => day(a.published_at));
  const first = days[0] ?? day(shift.period_start);
  const last = days.at(-1) ?? first;
  const span = daySpan(first, last);
  const categories = tally(articles.flatMap((a) => a.categories));
  const mix = categories.length > 0 ? categories : tally(articles.map((a) => a.source));
  const perDay = tally(days).sort((a, b) => a.name.localeCompare(b.name));
  const interpretation = shift.interpretation;
  const rankOf = new Map(shift.articles.map((a) => [a.article_id, a.rank]));
  const ranks = (ids: number[]) =>
    ids.length === 0
      ? "-"
      : ids
          .map((id) => rankOf.get(id))
          .sort((a, b) => (a ?? Infinity) - (b ?? Infinity))
          .map((rank) => `#${rank ?? "?"}`)
          .join(", ");

  return (
    <>
      <Band>
        <div className="band-actions">
          <BackButton fallback={href.shift(shift.run, shift.id)} label="Back to detail view" />
          <span className="pill pill-primary pill-static">Analytics</span>
        </div>
        <div className="band-title">
          <p className="eyebrow eyebrow-accent">Analyst view</p>
          <h1 className="display">{topicName(shift.topic_id, shift.topic_label)}</h1>
          <p className="band-date">Shift detected on {date(shift.period_start, "long")}</p>
        </div>
      </Band>
      <div className="page stack">
        {articles.length === 0 ? (
          <Empty title="No articles are attributed to this shift." />
        ) : (
          <>
            <dl className="grid-tiles">
              <Stat
                label="Articles"
                value={count(articles.length)}
                detail="attributed to the shift"
              />
              <Stat
                label={categories.length > 0 ? "Categories" : "Sources"}
                value={count(mix.length)}
                detail={categories.length > 0 ? "distinct categories" : "distinct sources"}
              />
              <Stat
                label="Period"
                value={`${count(span)} ${span === 1 ? "day" : "days"}`}
                detail={`${date(first, "medium")} to ${date(last, "medium")}`}
              />
              <Stat
                label="Density"
                value={decimal(articles.length / span, 1)}
                detail="articles per day"
              />
            </dl>
            <div className="split split-chart">
              <Card eyebrow="Timeline" title="Articles per day">
                <ColumnBars
                  label="Attributed articles per day"
                  items={perDay.map((d) => ({ day: d.name, value: d.value }))}
                />
              </Card>
              <Card eyebrow="Mix" title={categories.length > 0 ? "Category mix" : "Source mix"}>
                <BarList
                  label={categories.length > 0 ? "Categories" : "Sources"}
                  items={mix.map((m) => ({ key: m.name, name: m.name, value: m.value }))}
                />
              </Card>
            </div>
          </>
        )}

        <div className="split split-keywords">
          <Card eyebrow="Model internals" title="Keyword attribution">
            <p className="note">
              Keywords whose c-TF-IDF weight changed most between the compared periods.
            </p>
            {shift.keywords.length === 0 ? (
              <Empty title="No keyword changes for this shift." />
            ) : (
              <div className="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th>Keyword</th>
                      <th>Change</th>
                      <th className="num">Weight</th>
                      <th className="num">Rank</th>
                    </tr>
                  </thead>
                  <tbody>
                    {shift.keywords.map((k) => (
                      <tr key={k.term}>
                        <td>
                          <strong>{term(k.term)}</strong>
                        </td>
                        <td>
                          <ChangeBadge change={k.change} />
                        </td>
                        <td className="num">{weightChange(k)}</td>
                        <td className="num">{rankChange(k)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </Card>
          <Card eyebrow="Analyst insights" title="The signal in context">
            <div className="panel">
              <h3>Detected signal</h3>
              <div className="badges">
                <SignalBadge type={shift.signal_type} />
              </div>
              <p>
                {articles.length > 0
                  ? `Detected from ${count(articles.length)} ${articles.length === 1 ? "article" : "articles"} over ${count(span)} ${span === 1 ? "day" : "days"}, score ${decimal(shift.score)}.`
                  : "No articles are attributed to this signal."}
              </p>
            </div>
            <div className="panel">
              <h3>Narrative core</h3>
              <p>{shift.summary ?? NO_INTERPRETATION}</p>
            </div>
          </Card>
        </div>

        {interpretation && (
          <Card eyebrow="Model internals" title="Grounding of the interpretation">
            <div className="badges">
              <GroundingFlag low={interpretation.low_grounding} />
              <span className="muted">
                Term coverage {percent(interpretation.term_coverage)} · disagreements{" "}
                {interpretation.coverage_disagreements ?? "-"}
              </span>
            </div>
            <p className="note">
              Term coverage is the share of cited keywords that occur in the attributed articles;
              below 80% the interpretation is flagged as low coverage.
            </p>
            {interpretation.grounding.length > 0 && (
              <div className="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th>Keyword</th>
                      <th>Cited in</th>
                      <th>Found in</th>
                    </tr>
                  </thead>
                  <tbody>
                    {interpretation.grounding.map((g) => {
                      const missing = g.cited_in.some((id) => !g.found_in.includes(id));
                      return (
                        <tr key={g.term}>
                          <td>
                            {term(g.term)}
                            {missing && (
                              <span className="flag flag-warning flag-inline">
                                <span aria-hidden="true">!</span> not found
                              </span>
                            )}
                          </td>
                          <td>{ranks(g.cited_in)}</td>
                          <td>{ranks(g.found_in)}</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            )}
            {shift.llm_call && (
              <>
                <h3>LLM call</h3>
                <CallFacts call={shift.llm_call} />
              </>
            )}
          </Card>
        )}

        <Card eyebrow="Model internals" title="Driver articles of the topic">
          <p className="note">
            The articles nearest the topic&apos;s centre, independent of this shift.
          </p>
          {diagnostics.data ? (
            <DriverTable diagnostics={diagnostics.data} run={shift.run} />
          ) : diagnostics.error ? (
            <Empty title="No driver articles for this topic." />
          ) : (
            <Loading label="Loading driver articles" />
          )}
        </Card>
      </div>
    </>
  );
}

export function ShiftAnalyticsPage() {
  const { run = "", shiftId = "" } = useParams();
  const valid = /^\d+$/.test(shiftId);
  const shift = useApi<ShiftDetail>(valid ? `/shifts/${shiftId}` : null);
  if (!valid) {
    return (
      <div className="page">
        <Empty title="Shift not found" />
      </div>
    );
  }
  return (
    <Async state={shift} label="Loading shift" page>
      {(data) =>
        data.run === run ? (
          <Analytics shift={data} />
        ) : (
          <Navigate to={href.shiftAnalytics(data.run, data.id)} replace />
        )
      }
    </Async>
  );
}
