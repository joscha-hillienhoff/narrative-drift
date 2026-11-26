import { useState } from "react";
import { Link, useNavigate, useParams, useSearchParams } from "react-router";

import {
  apiPath,
  sendJson,
  type Page,
  type UserShiftSummary,
  type UserTopic,
  type UserTopicArticle,
  type UserTopicDetail,
} from "../api";
import {
  BackButton,
  Band,
  Card,
  Keywords,
  Pagination,
  Stat,
  UserTopicBadge,
} from "../components/Bits";
import { KindLegend, TrendChart } from "../components/Charts";
import { RangeBar } from "../components/RangeBar";
import { ShiftCards } from "../components/ShiftCards";
import { Async, Empty, Loading } from "../components/States";
import { DeleteButton, UserTopicForm } from "../components/UserTopicForm";
import { count, date, dateTime, day, decimal, signalName } from "../format";
import { HISTORY_PRESETS, type Range } from "../ranges";
import { href, intParam, runApi } from "../routes";
import { useAllPages, useApi } from "../useApi";

const ARTICLES = 10;

function VolumeChart({ detail, shifts }: { detail: UserTopicDetail; shifts: UserShiftSummary[] }) {
  const [range, setRange] = useState<Range>({ since: null, until: null });
  const days = detail.history.map((p) => day(p.period_start));
  const visible = detail.history.filter((_, i) => {
    const d = days[i]!;
    return (range.since === null || d >= range.since) && (range.until === null || d <= range.until);
  });
  const indexOf = new Map(visible.map((p, i) => [p.checkpoint_id, i]));
  return (
    <>
      <RangeBar
        presets={HISTORY_PRESETS}
        first={days[0]!}
        last={days.at(-1)!}
        value={range}
        onChange={setRange}
      />
      {visible.length === 0 ? (
        <Empty title="No article history in this period." />
      ) : (
        <TrendChart
          label={`Matched articles per period for ${detail.topic.name}`}
          periods={visible.map((p) => p.period_start)}
          series={[
            {
              name: "Matched articles",
              color: "var(--series-7)",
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

function MatchedArticles({ run, topicId }: { run: string; topicId: number }) {
  const [params] = useSearchParams();
  const offset = intParam(params, "offset", 0);
  const articles = useApi<Page<UserTopicArticle>>(
    apiPath(runApi(run, `/user-topics/${topicId}/articles`), { limit: ARTICLES, offset }),
  );
  return (
    <Async state={articles} label="Loading the matched articles">
      {(page) =>
        page.items.length === 0 ? (
          <Empty title="No articles matched in this run." />
        ) : (
          <>
            <p className="muted">
              {count(page.total)} matched {page.total === 1 ? "article" : "articles"}, newest first
            </p>
            <ul className="card-list" aria-label="Matched articles">
              {page.items.map((a) => (
                <li key={a.id} className="article-card">
                  <p className="article-card-meta">
                    <span className="badge badge-source">{a.source}</span>
                    <span>{dateTime(a.published_at)}</span>
                    <span className="badge">
                      {a.keyword_hit ? "Contains a keyword" : "Close in meaning"}
                    </span>
                    <span className="muted">Distance {decimal(a.distance, 3)}</span>
                  </p>
                  <h3 className="article-card-title">
                    <Link to={href.article(run, a.id)}>{a.title}</Link>
                  </h3>
                  {a.excerpt && <p className="article-card-text">{a.excerpt}</p>}
                </li>
              ))}
            </ul>
            <Pagination total={page.total} limit={ARTICLES} offset={offset} />
          </>
        )
      }
    </Async>
  );
}

function UserTopicView({
  run,
  detail,
  shifts,
  onSaved,
}: {
  run: string;
  detail: UserTopicDetail;
  shifts: UserShiftSummary[] | undefined;
  onSaved: () => void;
}) {
  const navigate = useNavigate();
  const [editing, setEditing] = useState(false);
  const { topic, result, history } = detail;
  const newestFirst = shifts ? [...shifts].reverse() : undefined;
  const latest = history.at(-1);
  return (
    <>
      <Band>
        <div className="band-actions">
          <BackButton fallback={href.topics(run)} />
          <div className="band-actions-right">
            <button type="button" className="pill" onClick={() => setEditing(!editing)}>
              {editing ? "Close editing" : "Edit"}
            </button>
            <DeleteButton
              name={topic.name}
              onDelete={() =>
                sendJson("DELETE", `/user-topics/${topic.id}`).then(() =>
                  navigate(href.userTopics(run)),
                )
              }
            />
          </div>
        </div>
        <div className="band-title">
          <div className="badges">
            <UserTopicBadge />
            <span className="muted">Defined {date(topic.created_at, "medium")}</span>
          </div>
          <h1 className="display">{topic.name}</h1>
          <p className="lead">{topic.description || "No description for this topic."}</p>
          <dl className="grid-stats">
            <Stat
              label="First matched"
              value={result?.first_period_start ? date(result.first_period_start, "medium") : "-"}
            />
            <Stat label="With a keyword" value={result ? count(result.keyword_articles) : "-"} />
            <Stat label="Matched articles" value={result ? count(result.matched_articles) : "-"} />
            <Stat label="Detected shifts" value={result ? count(result.shifts) : "-"} />
          </dl>
        </div>
      </Band>
      <div className="page stack">
        {editing && (
          <Card eyebrow="Definition" title="Edit your topic">
            <UserTopicForm
              initial={topic}
              submitLabel="Save changes"
              onSubmit={(input) =>
                sendJson<UserTopic>("PUT", `/user-topics/${topic.id}`, input).then(() => {
                  setEditing(false);
                  onSaved();
                })
              }
              onCancel={() => setEditing(false)}
            />
          </Card>
        )}
        <div className="grid-2">
          <Card eyebrow="Definition" title="Your keywords">
            <Keywords keywords={topic.keywords} />
            <p className="note">
              Articles containing one of them match, and so do articles whose embedding is as close
              to the keyword articles&apos; mean as most of them
              {result?.threshold != null &&
                ` (cosine distance up to ${decimal(result.threshold, 3)})`}
              .
            </p>
          </Card>
          <Card eyebrow="Keywords" title="What the articles are about now">
            {latest && latest.keywords.length > 0 ? (
              <>
                <Keywords keywords={latest.keywords} />
                <p className="note">
                  Keywords of the articles matched in the weeks up to{" "}
                  {date(latest.period_start, "medium")}.
                </p>
              </>
            ) : (
              <Empty title="No matched articles yet." />
            )}
          </Card>
        </div>
        <Card eyebrow="History" title="Matched articles and shifts">
          {result === null ? (
            <Empty title="Not computed in this run yet.">
              <p>
                Run <code>narrative-drift user-topics run</code> to match it.
              </p>
            </Empty>
          ) : history.length === 0 ? (
            <Empty title="No article of this run contains one of the keywords." />
          ) : (
            <VolumeChart detail={detail} shifts={shifts ?? []} />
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
        <Card eyebrow="Articles" title="Matched articles">
          <MatchedArticles run={run} topicId={topic.id} />
        </Card>
      </div>
    </>
  );
}

export function UserTopicPage() {
  const { run = "", userTopicId = "" } = useParams();
  const valid = /^\d+$/.test(userTopicId);
  const detail = useApi<UserTopicDetail>(
    valid ? apiPath(runApi(run, `/user-topics/${userTopicId}`), { keywords: 12 }) : null,
  );
  const shifts = useAllPages<UserShiftSummary>(
    valid ? apiPath("/user-topic-shifts", { run, user_topic_id: userTopicId }) : null,
  );
  if (!valid) {
    return (
      <div className="page">
        <Empty title="Topic not found" />
      </div>
    );
  }
  const reload = () => {
    detail.reload();
    shifts.reload();
  };
  return (
    <Async state={detail} label="Loading topic" page>
      {(data) => (
        <UserTopicView
          key={`${data.topic.id} ${data.topic.updated_at}`}
          run={run}
          detail={data}
          shifts={shifts.data}
          onSaved={reload}
        />
      )}
    </Async>
  );
}
