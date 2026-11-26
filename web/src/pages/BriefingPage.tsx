import { Link, useParams, useSearchParams } from "react-router";

import { apiPath, type BriefingDetail, type BriefingSummary, type Page } from "../api";
import { Band, Card, Stat, UserTopicBadge } from "../components/Bits";
import { ShiftCards } from "../components/ShiftCards";
import { Async, Empty, ErrorState, Loading } from "../components/States";
import { count, date, dateTime, topicName, usd } from "../format";
import { href, intParam, runApi } from "../routes";
import { useApi, type ApiState } from "../useApi";

const HISTORY = 10;
const DAY = /^\d{4}-\d{2}-\d{2}$/;
const weekday = new Intl.DateTimeFormat("en-GB", { weekday: "long", timeZone: "UTC" });

function longDay(day: string): string {
  return `${weekday.format(new Date(`${day}T00:00:00Z`))}, ${date(day, "long")}`;
}

function articles(n: number): string {
  return `${count(n)} ${n === 1 ? "article" : "articles"}`;
}

function NotMentioned({ cited }: { cited: boolean }) {
  return cited ? null : <span className="note">Not mentioned in the briefing</span>;
}

function TopicInputs({ briefing }: { briefing: BriefingDetail }) {
  const { run, day } = briefing;
  if (briefing.topics.length === 0) return <Empty title="No topic had articles on this day." />;
  const max = Math.max(1, ...briefing.topics.map((t) => t.article_count));
  return (
    <ul className="bar-list" aria-label="Most active topics of the day">
      {briefing.topics.map((t) => (
        <li key={t.rank}>
          <div className="bar-row">
            {t.user_topic_id !== null ? (
              <span className="bar-head">
                <span className="bar-name">
                  <Link to={href.userTopic(run, t.user_topic_id)}>{t.label}</Link>{" "}
                  <UserTopicBadge />
                </span>
                <span className="nowrap">{articles(t.article_count)}</span>
              </span>
            ) : (
              <span className="bar-head">
                <Link className="bar-name" to={href.topic(run, t.topic_id!)}>
                  {topicName(t.topic_id!, t.label)}
                </Link>
                <Link
                  className="nowrap"
                  to={href.articles(run, { topic: t.topic_id!, since: day, until: day })}
                >
                  {articles(t.article_count)}
                </Link>
              </span>
            )}
            <span className="bar-track">
              <span className="bar-fill" style={{ width: `${(t.article_count / max) * 100}%` }} />
            </span>
            <NotMentioned cited={t.cited} />
          </div>
        </li>
      ))}
    </ul>
  );
}

function OutlierInputs({ briefing }: { briefing: BriefingDetail }) {
  const { run, day } = briefing;
  const cited = briefing.outliers.filter((o) => o.cited);
  return (
    <>
      {cited.length > 0 && (
        <ol className="grid-articles briefing-outliers" aria-label="Outliers named in the briefing">
          {cited.map((o) => (
            <li key={o.article_id}>
              <Link className="article-tile" to={href.article(run, o.article_id)}>
                <span className="eyebrow eyebrow-accent">Outlier</span>
                <span className="article-tile-title">{o.title}</span>
                <span className="muted">{dateTime(o.published_at)}</span>
              </Link>
            </li>
          ))}
        </ol>
      )}
      {briefing.outlier_count > 0 && (
        <p className="briefing-more">
          <Link to={href.articles(run, { outliers: true, since: day, until: day })}>
            All {count(briefing.outlier_count)}{" "}
            {briefing.outlier_count === 1 ? "outlier" : "outliers"} of the day
          </Link>
        </p>
      )}
    </>
  );
}

function Grounding({ briefing }: { briefing: BriefingDetail }) {
  if (!briefing.low_grounding) {
    return (
      <span className="flag flag-ok">
        <span aria-hidden="true">✓</span> Every input it names was in the prompt
      </span>
    );
  }
  return (
    <span className="flag flag-warning">
      <span aria-hidden="true">!</span>{" "}
      {briefing.unknown_references > 0
        ? `It named ${count(briefing.unknown_references)} ${briefing.unknown_references === 1 ? "input that was" : "inputs that were"} not in the prompt`
        : "It names none of its inputs"}
    </span>
  );
}

function Briefing({ briefing }: { briefing: BriefingDetail }) {
  const { run, day, llm_call: call } = briefing;
  return (
    <div className="stack">
      <Card eyebrow="News of the day">
        <p className="briefing-text">{briefing.news_overview}</p>
        <p className="eyebrow">Most active topics</p>
        <TopicInputs briefing={briefing} />
        <p className="briefing-more">
          <Link to={href.articles(run, { since: day, until: day })}>
            All {articles(briefing.article_count)} of the day
          </Link>
        </p>
      </Card>

      <Card eyebrow="Shifts of the past 7 days">
        <p className="briefing-text">{briefing.shifts_summary}</p>
        {briefing.shifts.length === 0 ? (
          <Empty title="No interpreted shift in the past 7 days." />
        ) : (
          <ShiftCards shifts={briefing.shifts} rail={false} label="Shifts the briefing covers" />
        )}
      </Card>

      <Card eyebrow="What did not fit">
        <p className="briefing-text">{briefing.outliers_summary}</p>
        <OutlierInputs briefing={briefing} />
      </Card>

      <Card className="card-violet" eyebrow="How it was written">
        <div className="badges">
          <Grounding briefing={briefing} />
        </div>
        <dl className="grid-stats briefing-call">
          <Stat label="Model" value={call.model} detail={call.provider} />
          <Stat
            label="Tokens"
            value={count(call.input_tokens + call.output_tokens)}
            detail={`${count(call.input_tokens)} in · ${count(call.output_tokens)} out`}
          />
          <Stat
            label="Cost"
            value={call.cost_usd === null ? "Unpriced" : usd(call.cost_usd)}
            detail={call.cache_hit ? "Replayed from a recording" : undefined}
          />
          <Stat label="Prompt" value={call.prompt_version} />
        </dl>
        <p className="note">
          A language model wrote this briefing from the topics, shifts and outliers listed above,
          and named the inputs it mentions. Those references are checked against the prompt; the
          text itself is not.
        </p>
      </Card>
    </div>
  );
}

function History({
  run,
  selected,
  history,
  offset,
}: {
  run: string;
  selected: string | null;
  history: ApiState<Page<BriefingSummary>>;
  offset: number;
}) {
  const page = history.data;
  const query = (value: number) => (value > 0 ? `?offset=${value}` : "");
  const here = selected ? href.briefing(run, selected) : href.briefings(run);
  return (
    <Card eyebrow="History">
      {history.error ? (
        <ErrorState message={history.error.message} onRetry={history.reload} />
      ) : page === undefined ? (
        <Loading label="Loading the history" />
      ) : page.items.length === 0 ? (
        <p className="muted">No earlier briefings.</p>
      ) : (
        <>
          <ol className="briefing-history" aria-label="Daily briefings, newest first">
            {page.items.map((item) => (
              <li key={item.day}>
                <Link
                  to={`${href.briefing(run, item.day)}${query(offset)}`}
                  aria-current={item.day === selected ? "page" : undefined}
                >
                  <span className="muted">{date(item.day, "medium")}</span>
                  <span className="briefing-history-headline">{item.headline}</span>
                </Link>
              </li>
            ))}
          </ol>
          {page.total > HISTORY && (
            <nav className="briefing-pager" aria-label="History pages">
              {offset > 0 ? (
                <Link to={`${here}${query(Math.max(0, offset - HISTORY))}`}>Newer</Link>
              ) : (
                <span />
              )}
              {offset + HISTORY < page.total && (
                <Link to={`${here}${query(offset + HISTORY)}`}>Older</Link>
              )}
            </nav>
          )}
        </>
      )}
    </Card>
  );
}

export function BriefingPage() {
  const { run = "", day } = useParams();
  const [params] = useSearchParams();
  const offset = intParam(params, "offset", 0);
  const list = runApi(run, "/briefings");
  const history = useApi<Page<BriefingSummary>>(apiPath(list, { limit: HISTORY, offset }));
  const latest = useApi<Page<BriefingSummary>>(
    day === undefined ? apiPath(list, { limit: 1 }) : null,
  );
  const valid = day === undefined || DAY.test(day);
  const selected = valid ? (day ?? latest.data?.items[0]?.day ?? null) : null;
  const detail = useApi<BriefingDetail>(selected ? runApi(run, `/briefings/${selected}`) : null);

  let main;
  if (!valid) {
    main = <Empty title="Briefing not found" />;
  } else if (day === undefined && latest.data?.total === 0) {
    main = (
      <Empty title="No daily briefing yet">
        <p>
          Briefings are written by <code>narrative-drift briefing --run {run}</code>, one per day of
          the run.
        </p>
      </Empty>
    );
  } else if (day === undefined && latest.error) {
    main = <ErrorState message={latest.error.message} onRetry={latest.reload} />;
  } else {
    main = (
      <Async state={detail} label="Loading the briefing">
        {(data) => <Briefing briefing={data} />}
      </Async>
    );
  }

  const shown = detail.data;
  return (
    <>
      <Band>
        <div className="band-title">
          <p className="eyebrow eyebrow-accent">Daily briefing</p>
          <h1 className="display">{shown?.headline ?? "Daily briefing"}</h1>
          {shown && (
            <>
              <p className="band-date">{longDay(shown.day)}</p>
              <p className="lead">
                {articles(shown.article_count)}, {count(shown.outlier_count)}{" "}
                {shown.outlier_count === 1 ? "outlier" : "outliers"} and{" "}
                {count(shown.shifts.length)} {shown.shifts.length === 1 ? "shift" : "shifts"} in the
                past 7 days.
              </p>
            </>
          )}
        </div>
      </Band>
      <div className="page briefing-layout">
        <div className="briefing-main">{main}</div>
        <aside>
          <History run={run} selected={selected} history={history} offset={offset} />
        </aside>
      </div>
    </>
  );
}
