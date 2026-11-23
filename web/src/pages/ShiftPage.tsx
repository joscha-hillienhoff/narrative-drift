import { Link, Navigate, useParams } from "react-router";

import type { Interpretation, LLMCall, ShiftArticle, ShiftDetail, ShiftKeyword } from "../api";
import { ChangeBadge, GroundingFlag, PageHeader, SignalBadge } from "../components/Bits";
import { Async, Empty } from "../components/States";
import {
  classificationName,
  count,
  day,
  decimal,
  percent,
  signalName,
  topicName,
  usd,
} from "../format";
import { href } from "../routes";
import { useApi } from "../useApi";

const DETAIL_NAMES: Record<string, string> = {
  articles: "Articles",
  periods: "Periods",
  mean: "Mean",
  stddev: "Standard deviation",
  direction: "Direction",
  distance: "Centroid distance",
};

function detailValue(value: unknown): string {
  if (typeof value === "number") return Number.isInteger(value) ? count(value) : decimal(value, 3);
  if (typeof value === "string") return value;
  return JSON.stringify(value);
}

function weightAndRank(weight: number | null, rank: number | null): string {
  if (weight === null) return "-";
  return rank === null ? decimal(weight, 3) : `${decimal(weight, 3)} (#${rank})`;
}

function KeywordTable({ keywords }: { keywords: ShiftKeyword[] }) {
  if (keywords.length === 0) return <Empty title="No keyword changes recorded" />;
  return (
    <div className="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Keyword</th>
            <th>Change</th>
            <th className="num">Before</th>
            <th className="num">After</th>
          </tr>
        </thead>
        <tbody>
          {keywords.map((k) => (
            <tr key={k.term}>
              <td>{k.term.replaceAll("_", " ")}</td>
              <td>
                <ChangeBadge change={k.change} />
              </td>
              <td className="num">{weightAndRank(k.weight_before, k.rank_before)}</td>
              <td className="num">{weightAndRank(k.weight_after, k.rank_after)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="note">c-TF-IDF weight in the topic&apos;s keyword state, with its rank.</p>
    </div>
  );
}

function ArticleList({ articles, drift }: { articles: ShiftArticle[]; drift: boolean }) {
  if (articles.length === 0) return <Empty title="No attributed articles" />;
  return (
    <ol className="article-list">
      {articles.map((a) => (
        <li key={a.article_id}>
          <span className="rank">#{a.rank}</span>
          <div>
            <Link to={href.article(a.article_id)} className="article-title">
              {a.title}
            </Link>
            <p className="article-meta">
              <time dateTime={a.published_at}>{day(a.published_at)}</time>
              {" · "}
              <a href={a.url} target="_blank" rel="noreferrer noopener">
                Source <span aria-hidden="true">↗</span>
              </a>
              {" · "}
              {drift && a.displacement !== null
                ? `displacement ${decimal(a.displacement, 3)}`
                : `distance ${decimal(a.distance, 3)}`}
            </p>
            {a.summary && <p className="article-summary">{a.summary}</p>}
          </div>
        </li>
      ))}
    </ol>
  );
}

function InterpretationCard({
  interpretation,
  articles,
}: {
  interpretation: Interpretation;
  articles: ShiftArticle[];
}) {
  const rankOf = new Map(articles.map((a) => [a.article_id, a.rank]));
  const ranks = (ids: number[]) =>
    ids.length === 0
      ? "-"
      : ids
          .map((id) => rankOf.get(id))
          .sort((a, b) => (a ?? Infinity) - (b ?? Infinity))
          .map((rank) => `#${rank ?? "?"}`)
          .join(", ");
  return (
    <div className="card">
      <div className="interpretation-head">
        {interpretation.classification && (
          <span className="badge">{classificationName(interpretation.classification)}</span>
        )}
        <GroundingFlag low={interpretation.low_grounding} />
      </div>
      {interpretation.summary && <p className="lead">{interpretation.summary}</p>}
      {(interpretation.before_summary || interpretation.after_summary) && (
        <div className="before-after">
          <div>
            <h3>Before</h3>
            <p>{interpretation.before_summary ?? "-"}</p>
          </div>
          <div>
            <h3>After</h3>
            <p>{interpretation.after_summary ?? "-"}</p>
          </div>
        </div>
      )}
      {interpretation.justification && (
        <p>
          <span className="muted">Why: </span>
          {interpretation.justification}
        </p>
      )}
      <h3>Grounding</h3>
      <dl className="facts">
        <div>
          <dt>Term coverage</dt>
          <dd>{percent(interpretation.term_coverage)}</dd>
        </div>
        <div>
          <dt>Disagreements</dt>
          <dd>{interpretation.coverage_disagreements ?? "-"}</dd>
        </div>
      </dl>
      <p className="note">
        Term coverage is the share of cited keywords that occur in the attributed articles; below
        80% the interpretation is flagged as low coverage.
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
                      {g.term.replaceAll("_", " ")}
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
    </div>
  );
}

function CallCard({ call }: { call: LLMCall }) {
  return (
    <dl className="facts card">
      <div>
        <dt>Model</dt>
        <dd>
          {call.provider} / {call.model}
        </dd>
      </div>
      <div>
        <dt>Prompt version</dt>
        <dd>{call.prompt_version}</dd>
      </div>
      <div>
        <dt>Tokens</dt>
        <dd>
          {count(call.input_tokens)} in, {count(call.output_tokens)} out
        </dd>
      </div>
      <div>
        <dt>Cost</dt>
        <dd>{usd(call.cost_usd)}</dd>
      </div>
      <div>
        <dt>Latency</dt>
        <dd>{decimal(call.latency_ms, 0)} ms</dd>
      </div>
      <div>
        <dt>Replayed</dt>
        <dd>{call.cache_hit ? "Yes" : "No"}</dd>
      </div>
    </dl>
  );
}

function Shift({ shift }: { shift: ShiftDetail }) {
  const topic = topicName(shift.topic_id, shift.topic_label);
  const episode = shift.last_period_start !== shift.period_start;
  return (
    <>
      <PageHeader
        eyebrow={
          <>
            <SignalBadge type={shift.signal_type} /> Shift {shift.id}
          </>
        }
        title={
          <>
            {signalName(shift.signal_type)} of{" "}
            <Link to={href.topic(shift.run, shift.topic_id)}>{topic}</Link>
          </>
        }
      />
      <dl className="facts">
        <div>
          <dt>Onset</dt>
          <dd>{day(shift.period_start)}</dd>
        </div>
        {episode && (
          <div>
            <dt>Last period</dt>
            <dd>{day(shift.last_period_start)}</dd>
          </div>
        )}
        {shift.reference_period_start && (
          <div>
            <dt>Compared with</dt>
            <dd>{day(shift.reference_period_start)}</dd>
          </div>
        )}
        <div>
          <dt>Score</dt>
          <dd>{decimal(shift.score)}</dd>
        </div>
        {Object.entries(shift.details).map(([key, value]) => (
          <div key={key}>
            <dt>{DETAIL_NAMES[key] ?? key}</dt>
            <dd>{detailValue(value)}</dd>
          </div>
        ))}
      </dl>

      <section aria-labelledby="interpretation">
        <h2 id="interpretation">Interpretation</h2>
        {shift.interpretation ? (
          <InterpretationCard interpretation={shift.interpretation} articles={shift.articles} />
        ) : (
          <Empty title="Not interpreted">
            <p>
              Run <code>narrative-drift interpret</code> to explain this shift with an LLM.
            </p>
          </Empty>
        )}
      </section>

      <section aria-labelledby="keywords">
        <h2 id="keywords">Keyword changes</h2>
        <KeywordTable keywords={shift.keywords} />
      </section>

      <section aria-labelledby="articles">
        <h2 id="articles">Attributed articles</h2>
        <ArticleList articles={shift.articles} drift={shift.signal_type === "drift"} />
      </section>

      {shift.llm_call && (
        <section aria-labelledby="llm-call">
          <h2 id="llm-call">LLM call</h2>
          <CallCard call={shift.llm_call} />
        </section>
      )}
    </>
  );
}

export function ShiftPage() {
  const { run = "", shiftId = "" } = useParams();
  const valid = /^\d+$/.test(shiftId);
  const shift = useApi<ShiftDetail>(valid ? `/shifts/${shiftId}` : null);
  if (!valid) return <Empty title="Shift not found" />;
  return (
    <Async state={shift} label="Loading shift">
      {(data) =>
        data.run === run ? (
          <Shift shift={data} />
        ) : (
          <Navigate to={href.shift(data.run, data.id)} replace />
        )
      }
    </Async>
  );
}
