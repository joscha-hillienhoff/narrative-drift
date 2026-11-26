import { Link, useParams } from "react-router";

import {
  apiPath,
  type Page,
  type TopicIndexEntry,
  type TopicStatus,
  type UserTopicEntry,
} from "../api";
import {
  Keywords,
  PageHeader,
  Pagination,
  Pill,
  SearchField,
  Stat,
  StatusBadge,
  UserTopicBadge,
} from "../components/Bits";
import { Async, Empty } from "../components/States";
import { count, date, topicTitle } from "../format";
import { href, intParam, runApi } from "../routes";
import { useApi } from "../useApi";
import { useFilters } from "../useFilters";

const LIMIT = 20;
const STATUSES: (TopicStatus | null)[] = [null, "active", "retired"];
const STATUS_NAMES = { active: "Active", retired: "Retired" };
type Source = "detected" | "user";
const SOURCES: (Source | null)[] = [null, "detected", "user"];
const SOURCE_NAMES = { detected: "Detected", user: "Your topics" };

/** Whether a user topic matches the search text, by name, description or keyword. */
function matches(topic: UserTopicEntry, q: string): boolean {
  const needle = q.toLowerCase();
  return [topic.name, topic.description, ...topic.keywords].some((value) =>
    value.toLowerCase().includes(needle),
  );
}

function UserTopicCard({ run, topic }: { run: string; topic: UserTopicEntry }) {
  const result = topic.result;
  return (
    <li>
      <Link to={href.userTopic(run, topic.id)} className="topic-card topic-card-user">
        <span className="badges">
          <UserTopicBadge />
          <span className="muted">Defined by keywords</span>
        </span>
        <span className="topic-card-title">{topic.name}</span>
        {topic.description ? (
          <span className="topic-card-text">{topic.description}</span>
        ) : (
          <span className="topic-card-text placeholder">No description for this topic.</span>
        )}
        <Keywords
          keywords={result && result.keywords.length > 0 ? result.keywords : topic.keywords}
        />
        <dl className="grid-stats card-stats">
          <Stat
            label="First matched"
            value={result?.first_period_start ? date(result.first_period_start, "medium") : "-"}
          />
          <Stat
            label="Last matched"
            value={result?.last_period_start ? date(result.last_period_start, "medium") : "-"}
          />
          <Stat label="Articles" value={result ? count(result.matched_articles) : "-"} />
          <Stat label="Shifts" value={result ? count(result.shifts) : "-"} />
        </dl>
      </Link>
    </li>
  );
}

function UserTopics({ run, q }: { run: string; q: string }) {
  const topics = useApi<Page<UserTopicEntry>>(
    apiPath("/user-topics", { run, keywords: 8, limit: 200 }),
  );
  return (
    <section className="results" aria-labelledby="user-topics-heading">
      <div className="section-head">
        <p className="eyebrow" id="user-topics-heading">
          Your topics
        </p>
        <Link className="link-button" to={href.userTopics(run)}>
          Manage topics
        </Link>
      </div>
      <Async state={topics} label="Loading your topics">
        {(page) => {
          const shown = page.items.filter((t) => q === "" || matches(t, q));
          return shown.length === 0 ? (
            <Empty
              title={
                page.items.length === 0
                  ? "No topics of your own yet."
                  : "No topics of your own match."
              }
            >
              {page.items.length === 0 && (
                <p>
                  <Link to={`${href.userTopics(run)}?new`}>Define one</Link> by a name and keywords
                  to follow it here and on the timeline.
                </p>
              )}
            </Empty>
          ) : (
            <ul className="card-list" aria-label="Your topics">
              {shown.map((topic) => (
                <UserTopicCard key={topic.id} run={run} topic={topic} />
              ))}
            </ul>
          );
        }}
      </Async>
    </section>
  );
}

function TopicCard({ run, topic }: { run: string; topic: TopicIndexEntry }) {
  return (
    <li>
      <Link to={href.topic(run, topic.topic_id)} className="topic-card">
        <span className="badges">
          <StatusBadge status={topic.status} />
          <span className="muted">Topic #{topic.topic_id}</span>
        </span>
        <span className="topic-card-title">
          {topicTitle(topic.topic_id, topic.label, topic.keywords)}
        </span>
        {topic.description ? (
          <span className="topic-card-text">{topic.description}</span>
        ) : (
          <span className="topic-card-text placeholder">No description for this topic yet.</span>
        )}
        <Keywords keywords={topic.keywords} />
        <dl className="grid-stats card-stats">
          <Stat label="First detected" value={date(topic.first_period_start, "medium")} />
          <Stat label="Last detected" value={date(topic.last_period_start, "medium")} />
          <Stat label="Articles" value={count(topic.article_count)} />
          <Stat label="Shifts" value={count(topic.shifts)} />
        </dl>
      </Link>
    </li>
  );
}

export function TopicsPage() {
  const { run = "" } = useParams();
  const { params, set, reset } = useFilters();
  const q = params.get("q") ?? "";
  const raw = params.get("status");
  const status = raw === "active" || raw === "retired" ? raw : null;
  const rawSource = params.get("source");
  const source = rawSource === "detected" || rawSource === "user" ? rawSource : null;
  const offset = intParam(params, "offset", 0);
  const filtered = q !== "" || status !== null || source !== null;
  // Your topics have no status: they show unless detected topics alone, or a status, are asked.
  const showUser = source === "user" || (source === null && status === null && offset === 0);
  const showDetected = source !== "user";
  const topics = useApi<Page<TopicIndexEntry>>(
    !showDetected
      ? null
      : apiPath(runApi(run, "/topic-index"), {
          q: q || undefined,
          status,
          keywords: 8,
          limit: LIMIT,
          offset,
        }),
  );
  const total = topics.data?.total;

  return (
    <div className="page">
      <PageHeader
        eyebrow="Narratives"
        title="All topics"
        description="Every topic the streaming model found in this run, largest first, and the topics you defined yourself: search them and filter by source and status."
        aside={
          <>
            {showDetected && total !== undefined && (
              <span>{`${count(total)} detected ${total === 1 ? "topic" : "topics"}`}</span>
            )}
            <Link className="pill pill-primary" to={`${href.userTopics(run)}?new`}>
              + New topic
            </Link>
          </>
        }
      />
      <section className="card filters" aria-label="Filters">
        <SearchField
          value={q}
          placeholder="Label, description or keyword"
          onChange={(value) => set({ q: value })}
        />
        <div className="filter-row-2">
          <div className="filter-label">
            <span>Source</span>
            {filtered && (
              <button type="button" className="link-button" onClick={reset}>
                Reset filters
              </button>
            )}
          </div>
          <div className="pills" role="group" aria-label="Source">
            {SOURCES.map((s) => (
              <Pill
                key={s ?? "all"}
                pressed={source === s}
                onClick={() => set({ source: s, status: s === "user" ? null : status })}
              >
                {s === null ? "All" : SOURCE_NAMES[s]}
              </Pill>
            ))}
          </div>
        </div>
        {showDetected && (
          <div className="filter-row-2">
            <div className="filter-label">
              <span>Status of detected topics</span>
            </div>
            <div className="pills" role="group" aria-label="Status">
              {STATUSES.map((s) => (
                <Pill key={s ?? "all"} pressed={status === s} onClick={() => set({ status: s })}>
                  {s === null ? "All" : STATUS_NAMES[s]}
                </Pill>
              ))}
            </div>
          </div>
        )}
      </section>
      {showUser && <UserTopics run={run} q={q} />}
      {showDetected && (
        <div className="results">
          {source === null && showUser && (
            <div className="section-head">
              <p className="eyebrow">Detected topics</p>
            </div>
          )}
          <Async state={topics} label="Loading topics">
            {(page) =>
              page.items.length === 0 ? (
                <Empty title="No detected topics found">
                  <p>
                    {filtered
                      ? "Change the filters to see other topics."
                      : "This run has no topics yet."}
                  </p>
                </Empty>
              ) : (
                <ul className="card-list" aria-label="Detected topics">
                  {page.items.map((topic) => (
                    <TopicCard key={topic.topic_id} run={run} topic={topic} />
                  ))}
                </ul>
              )
            }
          </Async>
        </div>
      )}
      {showDetected && topics.data && (
        <Pagination total={topics.data.total} limit={LIMIT} offset={offset} />
      )}
    </div>
  );
}
